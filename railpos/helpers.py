"""
| Copyright (c) 2025
| Deutsches Zentrum für Luft- und Raumfahrt e.V. (DLR)
| Linder Höhe
| 51147 Köln

:Authors: Judith Heusel, Michael Roth, Keivan Kiyanfar, Erik Hedberg

:Version: 1.6.0

:Project: railpos

License
-------
This software is released under the 3-Clause BSD License.
Details about the license can be found in the LICENSE file.

Description
-------
Helper functions for data pre-processing and positioning.
"""

import logging
logger = logging.getLogger(__name__)

# Common Libs (numpy, pandas, ...)
import numpy as np
import shapely as shp
import scipy
from scipy import interpolate
from railpos.timestamps import assign_meastime_to_reftime
from collections.abc import Iterable


def contains_nan_coordinates(geom: shp.geometry.base.BaseGeometry):
    """
    Check if a geometry contains any nan coordinate value (only for 2d geometries/checking the first 2 dimensions).

    Parameters
    ----------
    geom : shp.geometry.base.BaseGeometry
        Input geometry.

    Returns
    -------
    bool
        True if geom contains any nan coordinate value.

    """
    coordinates = shp.get_coordinates(geom)
    return np.isnan(coordinates).any()

def convert_point_with_nan_coord_to_empty(point: shp.Point):
    """
    Convert a point to an empty point if it has any nan coordinate. Only for 2d geometries.

    Parameters
    ----------
    point : shp.Point
        Input Point geometry.

    Returns
    -------
    shp.Point
        Input if it does not contain a nan coordinate, empty point otherwise.

    """

    if not contains_nan_coordinates(point):
        return point
    else:
        return shp.empty(1, geom_type=shp.GeometryType.POINT)[0]

def extract_non_nan_coordinates(geom: shp.geometry.base.BaseGeometry):
    """
    Get all non-nan coordinates of a geometry.

    Parameters
    ----------
    geom : shp.geometry.base.BaseGeometry
        Input geometry.

    Returns
    -------
    valid_coordinates : np.ndarray
        Array of valid coordinates.

    """
    coordinates = shp.get_coordinates(geom)
    invalid_flags = np.isnan(coordinates).any(axis=1)
    valid_coordinates = coordinates[~invalid_flags]
    return valid_coordinates

def convert_line_with_nan_coord(line: shp.LineString):
    """
    Repair a LineString which contains nan coordinates. Only for LineStrings in the plane.
    Remove nan coordinates and built a valid geometry: LineString if possible, if not Point, else empty LineString.

    Parameters
    ----------
    line : shp.LineString
        Input LineString geometry.

    Returns
    -------
    Union[shp.Point, shp.LineString]
        Valid output geometry without nan coordinates.

    """

    if not contains_nan_coordinates(line):
        return line
    else:
        valid_coordinates = extract_non_nan_coordinates(line)
        try:
            valid_geom = shp.LineString(valid_coordinates)
        except (shp.errors.GEOSException, ValueError):
            try:
                valid_geom = shp.Point(valid_coordinates)
            except (shp.errors.GEOSException, ValueError):
                valid_geom = shp.empty(1, geom_type=shp.GeometryType.LINESTRING)[0]
    return valid_geom

def convert_linear_ring_with_nan_coord(linear_ring: shp.LinearRing):
    """
    Repair a LinearRing which contains nan coordinates. Only for 2d coordinates.
    Remove nan coordinates and built a valid geometry: LinearRing if possible, if not LineString, if not Point,
    else empty LinearRing. Does not guarantee that the result is a valid geometry.

    Parameters
    ----------
    linear_ring : shp.LinearRing
        Input geometry.

    Returns
    -------
    valid_geom : Union[shp.LinearRing, shp.Point, shp.LineString]
        Output geometry without nan coordinates.

    """
    if not contains_nan_coordinates(linear_ring):
        return linear_ring
    else:
        valid_coordinates = extract_non_nan_coordinates(linear_ring)
        try:
            valid_geom = shp.LinearRing(valid_coordinates)
        except (ValueError, shp.errors.GEOSException):
            try:
                valid_geom = shp.LineString(valid_coordinates)
            except (ValueError, shp.errors.GEOSException):
                if len(valid_coordinates) == 1:
                    valid_geom = shp.Point(valid_coordinates)
                else:
                    valid_geom = shp.empty(1, geom_type=shp.GeometryType.LINEARRING)[0]
        return valid_geom

def convert_polygon_with_nan_coord(polygon: shp.Polygon):
    """
    Repair a Polygon which contains nan coordinates. Only for 2d coordinates.
    Remove nan coordinates and built a valid geometry: LinearRing if possible, if not LineString, if not Point,
    else empty Polygon. Does not guarantee that the result is a valid geometry.

    Parameters
    ----------
    polygon : shp.Polygon
        Input geometry.

    Returns
    -------
    valid_geom : Union[shp.Polygon, shp.Point, shp.LineString]
        Output geometry without nan coordinates.

    """
    if not contains_nan_coordinates(polygon):
        return polygon
    else:
        valid_coordinates = extract_non_nan_coordinates(polygon)
        try:
            valid_geom = shp.Polygon(valid_coordinates)
        except (ValueError, shp.errors.GEOSException):
            try:
                valid_geom = shp.LineString(valid_coordinates)
            except (ValueError, shp.errors.GEOSException):
                if len(valid_coordinates) == 1:
                    valid_geom = shp.Point(valid_coordinates)
                else:
                    valid_geom = shp.empty(1, geom_type=shp.GeometryType.POLYGON)[0]
        return valid_geom


def remove_nan_coordinates(geom: shp.geometry.base.BaseGeometry):
    """
    Create a geometry without nan coordinates from the input geometry if it contains any nan coordinates.
    If the input is a collection, each element of the collection which contains nan coordinates will be repaired.

    Parameters
    ----------
    geom : shp.geometry.base.BaseGeometry
        Input geometry.

    Raises
    ------
    TypeError
        If the input is not a BaseGeometry.

    Returns
    -------
    BaseGeometry
        Repaired geometry without nan coordinates.

    """
    if isinstance(geom, shp.Point):
        return convert_point_with_nan_coord_to_empty(geom)
    elif isinstance(geom, shp.LineString):
        return convert_line_with_nan_coord(geom)
    elif isinstance(geom, shp.LinearRing):
        return convert_linear_ring_with_nan_coord(geom)
    elif isinstance(geom, shp.Polygon):
        return convert_polygon_with_nan_coord(geom)
    elif isinstance(geom, (shp.MultiPoint, shp.MultiLineString, shp.MultiPolygon, shp.GeometryCollection)):
        geoms = [remove_nan_coordinates(geometry) for geometry in geom.geoms]
        geom_types = [geometry.geom_type for geometry in geoms]
        if not len(np.unique(geom_types)) == 1:
            geom_type = shp.geometry.GeometryCollection
        else:
            geom_type = type(geom)
        geom = geom_type(geoms)
        return geom
    else:
        raise TypeError('Not a valid geometry.')


def get_valid_input_geometries(geometries: Iterable[shp.geometry.base.BaseGeometry]):
    """
    Clean input geometries (remove nan coordinates, empty geometries, None) and return the valid geometries together
    with a mask of the valid geometries. Useful if there are other arrays which correspond to the input geometries
    index-wise which have to be cleaned too.

    Parameters
    ----------
    geometries: Iterable[shp.geometry.base.BaseGeometry]
        Input geometries.

    Returns
    -------

    """
    mask_none = [i for i, geom in enumerate(geometries) if geom is not None]
    geoms = [remove_nan_coordinates(geom) for geom in geometries if geom is not None]
    mask_valid = [mask_none[i] for i, geom in enumerate(geoms) if not shp.is_empty(geom)]
    geometries_valid = [geometries[i] for i in mask_valid]
    return mask_valid, geometries_valid


def integrate_signal(signal: np.ndarray, timestamps: np.ndarray, bias: float = None):
    """
    Integrate a signal with respect to time.

    Parameters
    ----------
    signal : np.ndarray(float)
        Signal which will be integrated.
    timestamps : np.ndarray(float)
        Timestamps of the signal.
    bias : float, optional
        Will be subtracted from signal. If None, the mean of the signal is used.
        The default is None.

    Returns
    -------
    signal_integrated : np.ndarray
        Integrated signal.

    """
    if bias is None:
        bias = np.nanmean(signal)

    signal_integrated = signal.copy() - bias
    signal_integrated[0] = 0
    signal_integrated[1:] = np.nancumsum(np.diff(timestamps) * (signal[1:] - bias))

    return signal_integrated


def detect_duplicates(values: np.ndarray, ignore_zero_values: bool = True):
    """
    Detect positions in an array where the value is identical to the value in the precedent position.

    Parameters
    ----------
    values : np.ndarray.
        Input array to check for duplicates.
    ignore_zero_values : bool, optional
        If True, the value zero is ignored in the duplicate detection.
        The default is True.

    Returns
    -------
    duplicate_flag : np.ndarray(bool)
        Is True in index i if values[i] is a duplicate of values[i-1].

    """
    duplicate_flag = np.zeros(len(values), dtype='bool')
    for i, val in enumerate(values):
        if i == 0:
            pass

        if val == values[i - 1]:
            duplicate_flag[i] = True

    if ignore_zero_values:
        duplicate_flag[values == 0] = False

    return duplicate_flag


def filtfilt_lp(y: np.ndarray, f_cut: float = 0.05, filter_order=2, f_nyq=50):
    """
    Low pass filter an input signal using forward and backward filtering (scipy.signal.filtfilt).

    Parameters
    ----------
    y : np.ndarray
        Array with signal values.
    f_cut : float, optional
        Frequency used for low pass filtering. The default is 0.05.
    filter_order : int, optional
        Order of the utilised (Butterworth) filter. The default is 2.
    f_nyq : float, optional
        Nyquist frequency of the signal. The default is 50.

    Returns
    -------
    y_filt : np.ndarray
        Filtered values of y.

    """
    b_filt, a_filt = scipy.signal.butter(filter_order, f_cut / f_nyq)
    y_filt = scipy.signal.filtfilt(b_filt, a_filt, y)
    return y_filt


def filter_lp(y: np.ndarray, f_cut: float=0.05, filter_order=2, f_nyq=50):
    """
    Low pass filter an input signal using scipy.signal.lfilter.

    Parameters
    ----------
    y : np.ndarray
        Array with signal values.
    f_cut : float, optional
        Frequency used for low pass filtering. The default is 0.05.
    filter_order : int, optional
        Order of the utilised (Butterworth) filter. The default is 2.
    f_nyq : float, optional
        Nyquist frequency of the signal. The default is 50.

    Returns
    -------
    y_filt : np.ndarray
        Filtered values of y.

    """
    b_filt, a_filt = scipy.signal.butter(filter_order, f_cut/f_nyq)
    y_filt = scipy.signal.lfilter(b_filt, a_filt, y)
    return y_filt


def moving_average(x: np.ndarray, w: int):
    """
    Moving average filtering of a signal x with window length w

    Parameters
    ----------
    x : np.ndarray
        Input array.
    w : int
        Window length.

    Returns
    -------
    np.ndarray
        Filtered input array.

    """
    return np.convolve(x, np.ones(w), 'same') / w


def point2array(pt: shp.Point):
    """
    Convert a shp.Point to a coordinate numpy array.

    Parameters
    ----------
    pt : shp.Point
        The point whose coordinates are converted to a np.ndarray.

    Returns
    -------
    np.ndarray
        Array containing the coordinates of the point pt.

    """
    return np.array(pt.coords[0])


def is_sublist(list1: list, list2: list):
    """
    Check whether list1 is contained in list2

    Parameters
    ----------
    list1 : list
        First list for which it is checked if it is contained in the second list.
    list2 : list
        Second list for which it is checked if it contains the first list.

    Returns
    -------
    bool
        True if list1 is contained in list2.

    """
    for i in range(len(list2) - len(list1) + 1):
        if list2[i:i + len(list1)] == list1:
            return True
    return False

def is_int_like(x):
    """
    Check whether an input variable is int-like. 

    Parameters
    ----------
    x : any
        Input variable.

    Returns
    -------
    intflag : bool
        True if input variable is int-like.

    """
    return isinstance(x, (int, np.integer))

def check_iterable_of_ints(value, var_name="variable"):
    """
    Check whether the input variable is an iterable (list, tuple, ...) of int values.

    Parameters
    ----------
    value : any
        Input variable.
    var_name : str, optional
        Variable name for error info. The default is "variable".

    Raises
    ------
    TypeError
        Raised if the input is not an iterable of int values.

    Returns
    -------
    None.

    """
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        raise TypeError(f"{var_name} must be an iterable of ints, got {type(value).__name__}")
    for i, item in enumerate(value):
        if not is_int_like(item):
            raise TypeError(f"Element {i} of {var_name} must be int-like, got {type(item).__name__}")

def check_iterable_of_iterables_of_ints(value, var_name="variable"):
    """
    Check whether the input variable is an iterable with elements that are 
    iterables (lists, tuples, ...) of int values.

    Parameters
    ----------
    value : any
        Input variable.
    var_name : TYPE, optional
        Variable name for error info. The default is "variable".

    Raises
    ------
    TypeError
        Raised if the input is not an iterable of iterables of int values.

    Returns
    -------
    None.

    """
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        raise TypeError(f"{var_name} must be an iterable of iterables, got {type(value).__name__}")
    for i, inner in enumerate(value):
        if not (isinstance(inner, Iterable) and not isinstance(inner, (str, bytes))):
            raise TypeError(f"Element {i} of {var_name} must be an iterable, got {type(inner).__name__}")
        check_iterable_of_ints(inner, f"{var_name}[{i}]")


def driving_direction(imu_acc: np.ndarray, imu_times: np.ndarray, gnss_speed: np.ndarray, gnss_times: np.ndarray,
                      bias=None):
    """
    Classify forward/backward motion from IMU and GNSS value arrays.

    Parameters
    ----------
    imu_acc : np.ndarray(float)
        Contains longitudinal acceleration measured by the IMU.
    imu_times : np.ndarray(float)
        Timestamps of the acceleration values.
    gnss_speed : np.ndarray(float)
        GNSS speed values.
    gnss_times : np.ndarray(float)
        Timestamps of the GNSS speed values.
    bias : float, optional
        Bias of the acceleration values. If None, the mean is calculated.
        The default is None.

    Returns
    -------
    direction : int (+-1)
        Driving direction with respect to the orientation of the acceleration (IMU or vehicle coordinate frame).
        1 is forward, -1 is backward motion with respect to this coordinate frame.
    speed_errors : np.ndarray
        Difference between integrated longitudinal acceleration * calculated direction and GNSS speed.

    """

    # dead-reckoning of the IMU data
    speed_imu = integrate_signal(imu_acc, imu_times, bias=bias)

    # index vector, as long as the IMU data
    indices = assign_meastime_to_reftime(imu_times, gnss_times)

    # picks a subset of GNSS data
    speed_gnss_selection = gnss_speed[indices[indices >= 0]]

    # picks a subset of the integrated IMU data
    speed_imu_selection = speed_imu[indices >= 0]

    speed_errors = []
    for orientation in [-1, 1]:
        speed_difference = orientation * speed_gnss_selection - speed_imu_selection
        speed_errors.append(np.mean(np.abs(speed_difference)))

    if speed_errors[0] < speed_errors[1]:
        direction = -1  # backwards
    else:
        direction = 1  # forwards

    return direction, speed_errors


def standstill_from_gnss(gnss_times: np.ndarray, gnss_speed: np.ndarray, output_time: np.ndarray,
                         threshold: float = 0.1):
    """
    Calculate standstill flags based on GNSS speed and provide (interpolate) them for an output time vector (e.g.,
    the timestamps of a Kalman filter). It is assumed that the sampling frequency of the output time is higher than
    the sampling frequency of the GNSS data.

    Parameters
    ----------
    gnss_times : np.ndarray(float)
        GNSS timestamps.
    gnss_speed : : np.ndarray(float)
        GNSS speed.
    output_time: np.ndarray(float)
        Timestamps for which the standstill flag is returned.
    threshold: float, optional
        GNSS speeds below this threshold will be regarded as standstill. The default is 0.1.

    Returns
    -------
    standstill_kf : np.ndarray(bool)
        Contains the standstill flags with respect to the timestamps in output_time.

    """
    standstill_gnss = (gnss_speed < threshold)
    interpol_left = interpolate.interp1d(gnss_times, standstill_gnss, kind='previous',
                                         bounds_error=False, fill_value='extrapolate')
    standstill_kf_left = interpol_left(output_time)
    standstill_kf_left = np.array([bool(i) for i in standstill_kf_left])

    interpol_right = interpolate.interp1d(gnss_times, standstill_gnss, kind='next',
                                          bounds_error=False, fill_value='extrapolate')
    standstill_kf_right = interpol_right(output_time)
    standstill_kf_right = np.array([bool(i) for i in standstill_kf_right])

    standstill_kf = np.logical_and(standstill_kf_left, standstill_kf_right)
    standstill_shift = np.concatenate([np.zeros(1, dtype=bool),
                                       np.logical_and(standstill_kf_left[1:], standstill_kf_right[:-1])])
    standstill_kf = np.logical_or(standstill_kf, standstill_shift)
    return standstill_kf


def filter_array_to_interval(x, lower, upper, inclusive='both'):
    """
    Returns part of an input array with numerical values that are within
    given lower and upper bounds.

    Parameters
    ----------
    x : np.ndarray
        Input array.
    lower : float
        Lower bound.
    upper : float
        Upper bound.
    inclusive : str, optional
        Can be "both", "lower", "upper", "neither".

    Returns
    -------
    mask : np.ndarray
        Bool array of the same length as the input array.
    x_filtered : np.ndarray
        Filtered array for with values within the lower and upper bounds.
    """

    # set standard inclusive variable
    if inclusive not in ["both", "lower", "upper", "neither"]:
        inclusive = "both"

    if inclusive == "both":
        mask = (x <= upper) & (x >= lower)
    elif inclusive == "lower":
        mask = (x < upper) & (x >= lower)
    elif inclusive == "upper":
        mask = (x <= upper) & (x > lower)
    elif inclusive == "neither":
        mask = (x < upper) & (x > lower)

    # always returns a copy
    x_filtered = x[mask]

    return mask, x_filtered



if __name__ == "__main__":
    pass

