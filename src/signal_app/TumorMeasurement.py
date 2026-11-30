import numpy as np


class TumorMeasurement:

    # Kalibrointi: ml = CAL_A * area + CAL_B
    CAL_A = 0.0013
    CAL_B = 0.83

    def __init__(self, sample_rate: int = 50_000):
        self.sample_rate = sample_rate
        self.tumor_measurement = {}

    def area_to_ml(self, area: float) -> float:
        return max(self.CAL_A * area + self.CAL_B, 0.0)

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
                "estimated_volume_ml": 0.0,
            }
            return self.tumor_measurement

        peak_heights = peak_properties["prominences"]
        peak_widths_ms = peak_properties["widths_ms"]

        average_peak_height = float(np.mean(peak_heights))
        average_peak_width_ms = float(np.mean(peak_widths_ms))

        total_peak_area = 0.0

        for i in range(peak_count):
            peak_index = detected_peaks[i]

            left_index = max(int(np.floor(peak_properties["left_ips"][i])), 0)
            right_index = min(
                int(np.ceil(peak_properties["right_ips"][i])),
                len(signal) - 1
            )

            baseline = signal[peak_index] - peak_heights[i]
            peak_signal = signal[left_index:right_index + 1]
            corrected_signal = np.maximum(peak_signal - baseline, 0)

            peak_area = np.trapezoid(corrected_signal, dx=1 / self.sample_rate)
            total_peak_area += peak_area

        self.tumor_measurement = {
            "peak_count": peak_count,
            "average_peak_height": average_peak_height,
            "average_peak_width_ms": average_peak_width_ms,
            "total_peak_area": float(total_peak_area),
            "estimated_volume_ml": self.area_to_ml(total_peak_area),
        }

        print("Tumor measurement:", self.tumor_measurement)

        return self.tumor_measurement