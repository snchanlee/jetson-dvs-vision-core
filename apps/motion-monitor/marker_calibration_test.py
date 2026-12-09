"""Synthetic checks for the printed marker and the calibration quality gate."""
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from marker_calibration import DvsSamples, calibrate, detect_markers, fit_calibration


class MarkerCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.pairs = []
        for y in (80, 160, 240, 320, 400, 480, 560, 640):
            for x in (100, 260, 420, 580, 740, 860):
                self.pairs.append((np.array([x, y]), np.array([.55*x+.04*y+15, -.02*x+.5*y+20])))

    def test_known_planar_transform(self):
        result = fit_calibration(self.pairs)
        self.assertLess(result['error'], .01)
        self.assertLess(result['validation_p90'], .01)
        self.assertGreaterEqual(result['validation_count'], 5)

    def test_held_out_mismatch_rejected(self):
        bad = [(source, target + ([100, 90] if i % 5 == 0 else [0, 0]))
               for i, (source, target) in enumerate(self.pairs)]
        with self.assertRaises(ValueError):
            fit_calibration(bad)

    def test_svg_encodes_marker_zero(self):
        svg = ET.parse(Path(__file__).with_name('marker.svg')).getroot()
        path = next(element for element in svg.iter() if element.tag.endswith('path')).attrib['d']
        segments = re.findall(r'M(\d+)\s+(\d+)h(\d+)v1H(\d+)z', path)
        self.assertEqual(len(segments), 12)
        image = np.full((800, 800), 255, np.uint8)
        for x, y, width, end in segments:
            x, y, width, end = map(int, (x, y, width, end))
            self.assertEqual(x, end)
            image[100+y*100:100+(y+1)*100, 100+x*100:100+(x+width)*100] = 0
        _, ids, _ = detect_markers(image)
        self.assertEqual(ids.flatten().tolist(), [0])

    def test_stale_stream_detection(self):
        samples = DvsSamples()
        self.assertFalse(samples.stale(now=samples.started + 2.9))
        self.assertTrue(samples.stale(now=samples.started + 3.1))
        samples.frames.append((samples.started + 3.0, None))
        self.assertFalse(samples.stale(now=samples.started + 5.9))
        self.assertTrue(samples.stale(now=samples.started + 6.1))

    def test_calibration_aborts_on_frozen_dvs(self):
        with patch('marker_calibration.snapshot_grid', side_effect=ValueError('stale')):
            with patch('marker_calibration.camera_marker', return_value=np.array([200., 200.])):
                with patch('marker_calibration.available_mib', return_value=2000):
                    with patch('marker_calibration.PERIOD', .02), patch('marker_calibration.DURATION', 6):
                        with self.assertRaisesRegex(ValueError, 'DVS 수신이 3초 이상 멈춰'):
                            calibrate()


if __name__ == '__main__':
    unittest.main()
