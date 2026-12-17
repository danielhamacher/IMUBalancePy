"""IMUBalancePy: Auswertung von Gleichgewichtsmessungen aus IMU-Daten (Sensor in Höhe L5)."""
from importlib.metadata import PackageNotFoundError, version

from .balance import balance_parameters, band_parameters, remove_trend
from .io import read_dot_csv, read_imu_csv
from .pipeline import (analyze_data, analyze_folder, analyze_recording, body_acceleration, exclusion,
                       detect_name_source, find_recordings, orientation, recording_name, sampling_rate, split_constant,
                       split_name, write_results)
from .report import create_report, render_report, write_report
from .preprocessing import (body_axes, body_axes_from_gravity, earth_to_sensor, euler_to_quat, fill_missing_samples,
                            free_acceleration, gap_summary, highpass, horizontal_frame, lowpass, middle_window, quat_multiply,
                            sensor_to_earth, to_body_frame, to_horizontal_frame, unwrap_counter)

try:
    __version__ = version("imubalancepy")
except PackageNotFoundError:  # nicht installiert, z. B. direkt aus dem Quellordner
    __version__ = "unbekannt"

__all__ = ["analyze_data", "analyze_folder", "analyze_recording", "balance_parameters", "band_parameters", "body_acceleration",
           "body_axes", "body_axes_from_gravity", "create_report", "earth_to_sensor", "euler_to_quat", "exclusion",
           "detect_name_source", "find_recordings", "recording_name", "render_report", "split_constant", "split_name", "write_report",
           "write_results",
           "fill_missing_samples", "free_acceleration", "gap_summary", "highpass", "horizontal_frame", "lowpass",
           "middle_window", "orientation", "quat_multiply", "read_dot_csv", "read_imu_csv", "remove_trend", "sampling_rate", "sensor_to_earth",
           "to_body_frame", "to_horizontal_frame", "unwrap_counter"]
