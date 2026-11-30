
import numpy as np


class TumorMeasurement:

    def __init__(self, sample_rate: int = 50_000):
        self.sample_rate = sample_rate
        self.tumor_measurement = {}

    def calculate_tumor_size(
        self,
        signal: np.ndarray,
        detected_peaks: np.ndarray,
        peak_properties: dict
    ) -> dict:

        peak_count = len(detected_peaks)

        if peak_count == 0:
            self.tumor_measurement = {
                "peak_count": 0,
                "average_peak_height": 0.0,
                "average_peak_width_ms": 0.0,
                "total_peak_area": 0.0,
                "estimated_tumor_size": 0.0
            }
            return self.tumor_measurement

        # Get peak properties from the peak detector.
        peak_heights = peak_properties["prominences"]
        peak_widths_ms = peak_properties["widths_ms"]

        # Calculate average peak height.
        average_peak_height = float(np.mean(peak_heights))

        # Calculate average peak width.
        average_peak_width_ms = float(np.mean(peak_widths_ms))

        # Calculate the total area of detected peaks.
        total_peak_area = 0.0

        for i in range(peak_count):

            peak_index = detected_peaks[i]

            left_index = max(
                int(np.floor(peak_properties["left_ips"][i])),
                0
            )

            right_index = min(
                int(np.ceil(peak_properties["right_ips"][i])),
                len(signal) - 1
            )

            # Estimate the local baseline using peak prominence.
            baseline = signal[peak_index] - peak_heights[i]

            # Extract the signal section belonging to the peak.
            peak_signal = signal[left_index:right_index + 1]

            # Calculate the area above the baseline.
            corrected_signal = np.maximum(
                peak_signal - baseline,
                0
            )

            peak_area = np.trapezoid(
                corrected_signal,
                dx=1 / self.sample_rate
            )

            total_peak_area += peak_area

        # Use the total peak area as the tumour size indicator.
        estimated_tumor_size = float(total_peak_area)

        self.tumor_measurement = {
            "peak_count": peak_count,
            "average_peak_height": average_peak_height,
            "average_peak_width_ms": average_peak_width_ms,
            "total_peak_area": float(total_peak_area),
            "estimated_tumor_size": estimated_tumor_size
        }

        print("Tumor measurement:", self.tumor_measurement)

        return self.tumor_measurement
