#include "vision/server.hpp"
#include <csignal>
#include <cstdlib>
#include <httplib.h>
#include <iostream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <pthread.h>

namespace vision {
namespace {
void respond(httplib::Response& response, int status, const Json& data) {
    response.status = status;
    response.set_content(data.dump(), "application/json; charset=utf-8");
}

// The lease survives the request handler because the streaming provider runs later.
// release() is idempotent: an old response cannot clear a newer request's busy flag.
struct DescriptionLease {
    explicit DescriptionLease(std::atomic<bool>& flag) : flag(flag) {}
    ~DescriptionLease() {
        release();
    }
    void release() {
        if (!released.exchange(true))
            flag = false;
    }
    std::atomic<bool>& flag;
    std::atomic<bool> released{false};
};
} // namespace

int serve(const fs::path& root, const fs::path& web_root, const std::string& host, int port,
          const CameraConfig& camera) {
    // Handle termination from a normal thread, never from an async signal handler.
    sigset_t termination;
    sigemptyset(&termination);
    sigaddset(&termination, SIGTERM);
    sigaddset(&termination, SIGINT);
    pthread_sigmask(SIG_BLOCK, &termination, nullptr);
    ModelClient model(root);
    model.warm_image_encoder(camera.output_width, camera.output_height);
    Pipeline pipeline(root, model.busy, camera);
    httplib::Server server;
    std::atomic<int> stream_clients{0};
    std::atomic<bool> shutting_down{false};
    // MJPEG holds a worker per client. Leave workers available for control/description.
    server.new_task_queue = [] { return new httplib::ThreadPool(12); };
    server.set_payload_max_length(16 * 1024);
    server.set_read_timeout(5, 0);
    server.set_write_timeout(3, 0);
    server.set_tcp_nodelay(true);
    server.set_default_headers(
        {{"Cache-Control", "no-store"}, {"X-Content-Type-Options", "nosniff"}});
    server.set_exception_handler([](const auto&, auto& response, std::exception_ptr error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            respond(response, 400, {{"error", e.what()}});
        }
    });
    server.set_pre_routing_handler([&](const auto& request, auto& response) {
        if (shutting_down) {
            respond(response, 503, {{"error", "Server is stopping"}});
            return httplib::Server::HandlerResponse::Handled;
        }
        if (request.method == "POST" && request.has_header("Origin") &&
            request.get_header_value("Origin") != "http://" + request.get_header_value("Host")) {
            respond(response, 403, {{"error", "Origin rejected"}});
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.Get("/", [&](const auto&, auto& response) {
        response.set_content(read_file(web_root / "index.html"), "text/html; charset=utf-8");
    });
    for (const auto* name : {"app.js", "styles.css"}) {
        server.Get(std::string("/") + name, [&, name](const auto&, auto& response) {
            response.set_content(read_file(web_root / name), std::string(name) == "app.js"
                                                                 ? "text/javascript; charset=utf-8"
                                                                 : "text/css; charset=utf-8");
        });
    }
    const auto status = [&](const auto&, auto& response) {
        auto data = pipeline.state();
        data["camera"] = pipeline.camera().info();
        data.update({{"camera_on", pipeline.camera().active()},
                     {"model_ready", model.ready()},
                     {"busy", model.busy.load()},
                     {"available_mib", available_mib()},
                     {"last_image_encoder", model.last_image_encoder()},
                     {"model", "Qwen3.5 4B"},
                     {"detector", std::getenv("VISION_CAMERA_ONLY") ? "Disabled" :
                                  (std::getenv("VISION_EXTERNAL_DETECTIONS") ? "External YOLO" : "YOLO26s FP16")},
                     {"implementation", "C++17/CUDA"}});
        respond(response, 200, data);
    };
    server.Get("/api/status", status);
    server.Get("/api/analytics", status);
    server.Get("/frame.jpg", [&](const auto&, auto& response) {
        auto preview = pipeline.preview();
        if (!preview.jpeg)
            return respond(response, 503, {{"error", "카메라가 꺼져 있습니다."}});
        // The shared vector remains alive for the response; no JPEG copy per viewer.
        auto jpeg = preview.jpeg;
        response.set_content_provider(
            jpeg->size(), "image/jpeg",
            [jpeg](size_t offset, size_t length, httplib::DataSink& sink) {
                return sink.write(reinterpret_cast<const char*>(jpeg->data()) + offset, length);
            });
    });
    server.Get("/frame-raw.jpg", [&](const auto&, auto& response) {
        auto frame = pipeline.camera().snapshot();
        if (frame.bgr.empty())
            return respond(response, 503, {{"error", "Camera is not ready"}});
        std::vector<unsigned char> jpeg;
        if (!cv::imencode(".jpg", frame.bgr, jpeg, {cv::IMWRITE_JPEG_QUALITY, 82}))
            throw std::runtime_error("Raw JPEG encoding failed");
        response.set_content(reinterpret_cast<const char*>(jpeg.data()), jpeg.size(), "image/jpeg");
    });
    server.Get("/stream.mjpg", [&](const auto&, auto& response) {
        if (stream_clients.fetch_add(1) >= 4) {
            --stream_clients;
            return respond(response, 503,
                           {{"error", "미리보기 접속이 많습니다. 잠시 후 다시 시도해 주세요."}});
        }
        auto sequence = std::make_shared<uint64_t>(0);
        response.set_chunked_content_provider(
            "multipart/x-mixed-replace; boundary=frame",
            [&, sequence](size_t, httplib::DataSink& sink) {
                auto preview = pipeline.preview(*sequence);
                if (!preview.jpeg || !pipeline.camera().active()) {
                    sink.done();
                    return true;
                }
                if (preview.sequence == *sequence)
                    return true;
                *sequence = preview.sequence;
                std::string header = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     std::to_string(preview.jpeg->size()) + "\r\n\r\n";
                return sink.write(header.data(), header.size()) &&
                       sink.write(reinterpret_cast<const char*>(preview.jpeg->data()),
                                  preview.jpeg->size()) &&
                       sink.write("\r\n", 2);
            },
            [&](bool) { --stream_clients; });
    });
    server.Post("/api/start", [&](const auto&, auto& response) {
        pipeline.start();
        respond(response, 200, {{"ok", true}});
    });
    server.Post("/api/stop", [&](const auto&, auto& response) {
        pipeline.stop();
        respond(response, 200, {{"ok", true}});
    });
    server.Post("/api/settings", [&](const auto& request, auto& response) {
        auto body = Json::parse(request.body.empty() ? "{}" : request.body);
        pipeline.set_confidence(body.value("confidence", 0.35f));
        respond(response, 200, {{"ok", true}});
    });
    server.Post("/api/describe", [&](const auto& request, auto& response) {
        if (model.busy.exchange(true))
            return respond(response, 409,
                           {{"error", "현재 설명 중입니다. 완료 후 다시 요청해 주세요."}});
        auto lease = std::make_shared<DescriptionLease>(model.busy);
        auto started = Clock::now();
        auto body = Json::parse(request.body.empty() ? "{}" : request.body);
        auto frame = pipeline.camera().snapshot();
        Json geometry;
        auto payload = model.prepare(frame, body, configured_encoder(), &geometry);
        response.set_chunked_content_provider(
            "application/x-ndjson; charset=utf-8",
            [&, payload, geometry, started, stamp = frame.timestamp, lease](size_t, httplib::DataSink& sink) {
                const EventSink send = [&](const Json& event) {
                    Json message = event;
                    if (message["type"] == "done") message["input"] = geometry;
                    auto line = message.dump() + '\n';
                    return sink.write(line.data(), line.size());
                };
                try {
                    model.record(model.generate(payload, started, stamp, send));
                } catch (const std::exception& e) {
                    send({{"type", "error"}, {"error", e.what()}});
                }
                lease->release();
                sink.done();
                return true;
            });
    });
    std::cout << "Vision Studio C++ listening on " << host << ':' << port << std::endl;
    if (!server.bind_to_port(host, port))
        throw std::runtime_error("Cannot bind HTTP server");
    std::atomic<bool> finished{false};
    std::thread shutdown([&] {
        timespec timeout{0, 100000000};
        while (!finished) {
            int signal = sigtimedwait(&termination, nullptr, &timeout);
            if (signal != SIGTERM && signal != SIGINT)
                continue;
            while (!server.is_running() && !finished)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            shutting_down = true;
            // Release camera waiters before httplib drains streaming worker tasks.
            pipeline.stop();
            server.stop();
            break;
        }
    });
    bool listening = server.listen_after_bind();
    finished = true;
    shutdown.join();
    pipeline.stop();
    if (!listening)
        throw std::runtime_error("HTTP server stopped with an error");
    return 0;
}
} // namespace vision
