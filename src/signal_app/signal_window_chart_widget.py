# SPDX-FileCopyrightText: 2023 Joni Hyttinen <joni.hyttinen@uef.fi>
#
# SPDX-License-Identifier: MIT

# A signal widget for showing n points of a signal.
#
# Based on Qt for Python 6 data visualization tutorial [1]
#
# [1] https://doc.qt.io/qtforpython-6/tutorials/datavisualize/plot_datapoints.html
import logging
import time

#import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
#from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QLabel,
    QGroupBox,
)
from signal_app.detection_markers import DetectionMarkers

logger = logging.getLogger(__name__)


# Muuntaa CSV-muodossa olevan signaalitiedoston binääriseen muotoon.
# Muunnos tehdään rivi kerrallaan, jotta suurta signaalitiedostoa ei tarvitse
# ladata kokonaan muistiin. Muunnoksen etenemistä voidaan seurata ja muunnos
# voidaan myös peruuttaa.


class SignalWindowChartWidget(QWidget):
    def __init__(self):
        super().__init__()

        # Main layout for the chart and measurement boxes.
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Create two measurement boxes above the chart.
        measurement_layout = QHBoxLayout()
        measurement_layout.setSpacing(10)

         # Peak Detection box.
        self.peak_detection_box = QGroupBox("Peak Detection")
        self.peak_detection_box.setFixedHeight(145)

        peak_detection_layout = QVBoxLayout(self.peak_detection_box)
        peak_detection_layout.setSpacing(2)

        self.peak_count_label = QLabel("Waiting for data")
        self.peak_count_label.setAlignment(Qt.AlignCenter)
        self.peak_count_label.setStyleSheet(
            "font-size: 18pt; font-weight: bold;"
        )

        peak_detection_description = QLabel("Detected peaks")
        peak_detection_description.setAlignment(Qt.AlignCenter)

        peak_detection_layout.addWidget(self.peak_count_label)
        peak_detection_layout.addWidget(peak_detection_description)

        # Tumor Measurement box.
        self.tumor_measurement_box = QGroupBox("Tumor Measurement")
        self.tumor_measurement_box.setFixedHeight(145)
        tumor_measurement_layout = QVBoxLayout(self.tumor_measurement_box)

        self.tumor_size_label = QLabel("Waiting for data")
        self.tumor_size_label.setAlignment(Qt.AlignCenter)
        self.tumor_size_label.setStyleSheet(
            "font-size: 15pt; font-weight: bold;"
        )

        tumor_measurement_description = QLabel(
            "Signal-based measurements"
        )
        tumor_measurement_description.setAlignment(Qt.AlignCenter)

        self.tumor_details_label = QLabel("")
        self.tumor_details_label.setAlignment(Qt.AlignCenter)
        self.tumor_details_label.setStyleSheet(
            "font-size: 9pt;"
        )

        tumor_measurement_layout.addWidget(self.tumor_size_label)
        tumor_measurement_layout.addWidget(tumor_measurement_description)
        tumor_measurement_layout.addWidget(self.tumor_details_label) 

        # Add both boxes side by side.
        measurement_layout.addWidget(self.peak_detection_box)
        measurement_layout.addWidget(self.tumor_measurement_box)

        layout.addLayout(measurement_layout)

        # Create the signal chart.
        self.dynamic_canvas = FigureCanvas(Figure(figsize=(10, 3)))
        self._dynamic_ax = self.dynamic_canvas.figure.subplots()
        self._dynamic_line, = self._dynamic_ax.plot([], [])

        # Luodaan kuvaajaan punaiset merkit tunnistettuja signaalipiikkejä varten.
        # Create markers for displaying detected signal peaks on the chart.
        self.detection_markers = DetectionMarkers(self._dynamic_ax)

        self._dynamic_ax.grid(
            visible=True,
            which="both",
            axis="both",
            linestyle=":",
            linewidth=0.5
        )
        self._dynamic_ax.set_xlabel("Time")
        self._dynamic_ax.set_ylabel("Amplitude")
        self._dynamic_ax.set_title("Signal")

        layout.addWidget(self.dynamic_canvas)
        layout.addWidget(NavigationToolbar(self.dynamic_canvas, self))
    

        #self.dynamic_canvas = FigureCanvas(Figure(figsize=(10, 3)))
        #self._dynamic_ax = self.dynamic_canvas.figure.subplots()
        #self._dynamic_line, = self._dynamic_ax.plot([], [])

        #Luodaan kuvaajaan punaiset merkit tunnistettuja signaalipiikkejä varten. 
        # Create markers for displaying detected signal peaks on the chart.
        #self.detection_markers= DetectionMarkers(self._dynamic_ax)

        #self._dynamic_ax.grid(visible=True, which="both", axis="both", #linestyle=":", linewidth=0.5)
        #self._dynamic_ax.set_xlabel("Time")
        #self._dynamic_ax.set_ylabel("Amplitude")
        #self._dynamic_ax.set_title("Signal")

        #layout.addWidget(self.dynamic_canvas)
        #layout.addWidget(NavigationToolbar(self.dynamic_canvas, self))
        # Näytetään kasvaimen mittaustulos käyttöliittymässä.
        #self.tumor_size_label = QLabel("Tumor measurement: Waiting for #data", self)
        #self.tumor_size_label.setStyleSheet(
        
            #QLabel {
                #font-size: 12pt;
             #}
        #)
        #self.tumor_size_label.setFont(self.font())
        #self.tumor_size_label.adjustSize()
        #self.tumor_size_label.raise_()


        """
        # Keep linters happy by setting class fields in the __init__
        self.series: QLineSeries | None = None
        self.axis_x: QValueAxis | None = None
        self.axis_y: QValueAxis | None = None

        self.chart = QChart()
        self.chart.setAnimationOptions(QChart.AllAnimations)
        self.chart.setAnimationDuration(50)
        self.add_series("Amplitude")

        self.chart_view = QChartView(self.chart)
        self.chart_view.setRenderHint(QPainter.Antialiasing)

        self.main_layout = QHBoxLayout()
        size = QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.chart_view.setSizePolicy(size)
        self.main_layout.addWidget(self.chart_view)

        self.setLayout(self.main_layout)
        """

    def update_plot(self, x: np.ndarray, y: np.ndarray):
        if len(x) == 0 or len(y) == 0:
            return

        # Piirretään joka kymmenes piste (Jennin muutos)
        # Käytetään SignalAnalyzer-luokalta saatua signaalidataa kuvaajan piirtämiseen.7 Julia 18.10.
        # Use the signal data provided by SignalAnalyzer to draw the chart.

        plot_x = x
        plot_y = y

        # Poistetaan epäkelvot arvot
        valid = np.isfinite(plot_x) & np.isfinite(plot_y)
        plot_x = plot_x[valid]
        plot_y = plot_y[valid]

        if len(plot_y) == 0:
            return

        self._dynamic_line.set_data(plot_x, plot_y)
        self._dynamic_ax.set_xlim(plot_x.min(), plot_x.max())
        self._dynamic_ax.relim()
        self._dynamic_ax.autoscale_view(
            scalex=False,
            scaley=True
        )

        self._dynamic_ax.set_ylim(
            plot_y.min() - 100,
            plot_y.max() + 100
        )

        self.dynamic_canvas.draw_idle()





    #välittää havaintojen sijainnit detectionmarkers luokalle ja päivittää kuvaajan. 
    
    # Päivittää havaintomerkit kuvaajassa.
    # Update the detected peak markers and display the peak count in the chart title.
    def update_markers(self, x: np.ndarray, y: np.ndarray):
        self.detection_markers.update(x, y)
        # Update the Peak Detection box.
        self.peak_count_label.setText(str(len(x)))
        self._dynamic_ax.set_title("Signal")
        
        
        self.dynamic_canvas.draw_idle()
        
    @Slot(object)
    def update_tumor_size(self, tumor_size: dict):
        print("UI received tumor measurement:", tumor_size, flush=True)

        peak_count = tumor_size.get("peak_count", 0)
        average_height = tumor_size.get("average_peak_height", 0.0)
        average_width = tumor_size.get("average_peak_width_ms", 0.0)
        total_area = tumor_size.get("total_peak_area", 0.0)
        volume_ml = tumor_size.get("estimated_volume_ml", 0.0)

        self.tumor_size_label.setText(f"{volume_ml:.2f} ml")

        self.tumor_details_label.setText(
            f"Detected peaks: {peak_count}  |  "
            f"Average height: {average_height:.2f}\n"
            f"Average width: {average_width:.2f} ms  |  "
            f"Area: {total_area:.2f} ADC·s"
        )

        self.tumor_details_label.setText(
            f"Detected peaks: {peak_count}  |  "
            f"Average height: {average_height:.2f}\n"
            f"Average width: {average_width:.2f} ms"
        )
        #self.tumor_size_label.setText(
            #f"Tumor measurement: {tumor_size} detected peaks"
    #)
        #self.tumor_size_label.adjustSize()

    @Slot(float, float)
    def set_axis_y(self, min_y: float, max_y: float):
        if not np.isfinite(min_y) or not np.isfinite(max_y):
            return
        #self.axis_y.setMin(min_y)
        #self.axis_y.setMax(max_y)
        self._dynamic_ax.set_ylim(min_y, max_y)
        self.dynamic_canvas.draw_idle()

    #def resizeEvent(self, event):
        #super().resizeEvent(event)

        # Sijoitetaan mittaustulos vasempaan alakulmaan.
        #self.tumor_size_label.adjustSize()
        #self.tumor_size_label.move(
           # 375,
           # self.height() - self.tumor_size_label.height() - 30
    #)    

"""
    def add_series(self, name: str):
        self.series = QLineSeries()
        self.series.setName(name)

        self.chart.addSeries(self.series)

        self.axis_x = QValueAxis()
        self.axis_x.setTickCount(10)
        self.axis_x.setLabelFormat("%.2f")
        self.axis_x.setTitleText("Time")
        self.chart.addAxis(self.axis_x, Qt.AlignBottom)
        self.series.attachAxis(self.axis_x)

        self.axis_y = QValueAxis()
        self.axis_y.setTickCount(10)
        self.axis_y.setLabelFormat("%.2f")
        self.axis_y.setTitleText("Amplitude")
        self.chart.addAxis(self.axis_y, Qt.AlignLeft)
        self.series.attachAxis(self.axis_y)
"""
"""
    @Slot(np.ndarray, np.ndarray)
    def replace_array(
        self,
        x: np.ndarray,
        y: np.ndarray,
        do_not_try_fix_what_is_not_broken: bool = False,
    ):
        start_time = time.time()

        if not do_not_try_fix_what_is_not_broken:
            if (
                x.base is not None
                or y.base is not None
                or x.dtype != np.float64
                or y.dtype != np.float64
            ):
                # It looks like some condition is not being handled within replaceNp and the graph will not be updated.
                # Make float64 copies of the provided arrays. That *seems* to work.
                logger.debug(
                    "Trying to fix non-broken input arrays: x %s %s",
                    x.base is None,
                    x.dtype,
                )
                logger.debug(
                    "Trying to fix non-broken input arrays: y %s %s",
                    y.base is None,
                    y.dtype,
                )
                x = x if x.base is None else x.astype(np.float64).copy()
                y = y if y.base is None else y.astype(np.float64).copy()

        self.series.replaceNp(x, y)
        self.axis_x.setMin(x.min())
        self.axis_x.setMax(x.max())
        end_time = time.time()
        logger.debug(
            "Finished updating chart in %.2f ms", (end_time - start_time) * 1000
        )
"""