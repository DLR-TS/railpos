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
Functions for handling dataframes.
"""

import pandas as pd
import geopandas as gpd
import numpy as np

from helpers import convert_point_with_nan_coord_to_empty

# ========================
# Print DataFrame info
# ========================

def print_dataframe_unique(df: pd.DataFrame):
    """
    Convenience function to quickly print the values in each column
    of a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    None.

    """
    for col in df.columns:
        try:
            uniquevals = df[col].unique()
            uniquevals = list(uniquevals)
            if len(uniquevals)<10:
                print('Column:', col, 'has the values', uniquevals)
            else:
                print('Column:', col, 'has the values', uniquevals[:3], 'and more')
        except:
            print('Column:', col, 'does not work with the unique() function')

# ========================
# DataFrame column stuff
# ========================

def check_for_column(df: pd.DataFrame, column_name: str):
    """
    Checks if a DataFrame has a certain column. 

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Specifies the column of interest.

    Returns
    -------
    has_column : bool
        True if df has a column column_name. False otherwise.

    """
    has_column = column_name in df.columns
    return has_column

def get_column_index(df: pd.DataFrame, column_name: str):
    """
    Returns the integer index of a column in a DataFrame.

    The integer index can be used with iloc.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Specifies the column of interest.

    Returns
    -------
    column_index : int
        Integer index of the column. 

    Raises
    -------
    KeyError
        If df has no column column_name.

    """
    return df.columns.get_loc(column_name)

def rename_columns_inplace(df: pd.DataFrame, names_mapper: dict):
    """
    Rename columns of a dataframe given .

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    names_mapper : dict
        Mapping from old to new columns names.

    Returns
    -------
    None
        The function modifies the DataFrame in place.

    """
    df.rename(names_mapper, inplace=True)

def remove_column_inplace(df, column_name: str, verbose=False):
    """
    Removes a column from a DataFrame in place. Leaves the input DataFrame 
    unchanged if the column does not exist.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Specifies the column to be removed.
    verbose: bool, optional
        If True, some info is printed. 


    Returns
    -------
    None
        The function modifies the DataFrame in place.
    """
    if column_name in df.columns:
        df.drop(columns=[column_name], inplace=True)
    else:
        if verbose==True:
            print('There is no column ' + column_name) 

# ========================
# DataFrame row index stuff and sorting
# ========================

def check_row_index(df: pd.DataFrame):
    """
    Checks if a DataFrame has a simple integer-valued row index
    from 0 to len(df) without gaps.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    
    Returns
    -------
    has_simple_index : bool
        True if df has a simple integer index. False otherwise.

    """
    has_simple_index = all(df.index == range(len(df)))
    return has_simple_index

def sort_values_inplace(df: pd.DataFrame, by_column: str):
    """
    Sort DataFrame in place according to the values of a specific column 
    and reset index. The old index is dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    by_column : str
        Column name of the column used for sorting.

    Returns
    -------
    None
        The function modifies the DataFrame in place.
    """
    df.sort_values(by_column, inplace=True)
    df.reset_index(inplace=True, drop=True)

# ========================
# DataFrame splitting
# ========================

def split_df_unique(df: pd.DataFrame, column_name: str):
    """
    Split a DataFrame into multiple DataFrames according to
    all appearing values of a column (categorical).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Name of the column according to the DataFrame will be split.

    Returns
    -------
    df_dict : dict
        Dictionary containing the sub-DataFrames. Each DataFrame has
        the only one value in the column column_name.

    """
    unique_vals = df[column_name].unique()
    df_dict = {}
    for val in unique_vals:
        new_df = df[df[column_name] == val].copy()
        df.reset_index(inplace=True, drop=True)
        df_dict[val] = new_df.copy()
    return df_dict

# ========================
# Functions to return a DataFrame with a subset of the input data
# or remove part of the data
# ========================

def drop_rows_for_column_and_limits(df: pd.DataFrame, column_name: str, lower: float, upper: float):
    """
    Drops rows in which values of the column column_name are below lower and above upper limits.
    Assumes numerical data in the column of interest.
    Resets the index on the output DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Specifies the column based on whose values rows are dropped.
    lower : float
        Values below this value are dropped.
    upper : float
        Values above this value are dropped.

    Returns
    -------
    df_reduced : pd.DataFrame
        Output DataFrame with rows removed.
    """
    
    df_reduced = df.copy()    
    df_reduced.drop(index=df_reduced.index[df_reduced[column_name] < lower], inplace=True)
    df_reduced.reset_index(inplace=True, drop=True)
    df_reduced.drop(index=df_reduced.index[df_reduced[column_name] > upper], inplace=True)
    df_reduced.reset_index(inplace=True, drop=True)

    return df_reduced

def drop_rows_with_na_for_column(df: pd.DataFrame, column_name: str):
    """
    Drops rows in which values of the column column_name are below lower and above upper limits.
    Assumes numerical data in the column of interest.
    Resets the index.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column_name : str
        Specifies the column based on whose values rows are dropped.

    Returns
    -------
    df_reduced : pd.DataFrame
        Output DataFrame with rows removed.
    """
    df_reduced = df.dropna(subset=column_name)
    df_reduced.reset_index(drop=True, inplace=True)

    return df_reduced

def drop_rows_for_logical(df: pd.DataFrame, logical_index):
    """

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    logical_index : np.ndarray, pd.Series, list
        Contains len(df) boolean values. True means removal.

    Returns
    -------
    df_reduced : pd.DataFrame
        Output DataFrame with rows removed.
    """

    # fix to accept list input
    logical_index = np.array(logical_index)

    df_reduced = df[~logical_index].copy()
    df_reduced.reset_index(drop=True, inplace=True)
    
    return df_reduced

def filter_rows_for_column_and_limits(df, col_name, lower, upper, inclusive='both'):
    """
    Returns a new DataFrame in which the values in the column column_name are within
    the limits specified by lower and upper. 
    Assumes numerical data in the column of interest.
    Resets the index.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    col_name : str
        Specifies the column of interest based on which rows are returned.
    lower : float
        Values below this value are not returned.
    upper : float
        Values above this value are not returned.
    inclusive: str
        Specifies if filtered output includes the boundaries (open vs. closed interval).
        Options: {“both”, “neither”, “left”, “right”}, see pd.Series.between().
        The default is 'both'.

    Returns
    -------
    df_filtered
        New DataFrame that contains only values within the limits for the column of interest.
    """
    df_filtered = df.loc[df[col_name].between(lower, upper, inclusive=inclusive)].copy()
    df_filtered.reset_index(drop=True, inplace=True)
    
    return df_filtered


# ========================
# GeoDataFrame conversion
# ========================

def df2gdf(df: pd.DataFrame, lon_column: str = 'lon', lat_column: str = 'lat', epsg: int = 4326,
           decimation_factor: int = 1):
    """
    Convert a DataFrame which contains geospatial information into a GeoDataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame which will be converted. Must contain geospatial information from which geometries are created.
        Must contain columns specified by lon_column and lat_column. Default is geometry creation using longitudinal and
        lateral coordinates.
    lon_column : str, optional
        Specifies the column with longitudinal coordinates. The default is 'lon'.
    lat_column : str, optional
        Specifies the column with lateral coordinates. The default is 'lat'.
    epsg : int, optional
        Specifies the spatial reference system to create the geometries (to which the values in lon_column and
        lat_column relate). The default is 4326 for WGS84.
    decimation_factor : int, optional
        Factor by which the data is reduced. The default is 1.

    Returns
    -------
    gdf : gpd.GeoDataFrame
        A GeoDataFrame with geometries created from the values in lon_column and lat_column.

    Raises:
        KeyError: If either lon_column or lat_column are not contained in the columns of df or
        TypeError: If epsg is not an
        integer.
    """
    if lon_column not in df.columns or lat_column not in df.columns:
        raise KeyError('Either lon_column or lat_column not contained in columns of df.')

    if not isinstance(epsg, int):
        raise TypeError('EPSG must be an integer.')

    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon_column], df[lat_column]), crs=f"epsg:{epsg}")

    if decimation_factor > 1:
        gdf = gdf.iloc[::int(decimation_factor), :]
        gdf.reset_index(inplace=True)

    return gdf

def preprocess_gnss_gdf(gdf: gpd.GeoDataFrame):
    """
    Preprocess geometry values of a GeoDataFrame if there are coordinates with nan values. They are replaced by empty
    point geometries.

    Parameters
    ----------
    gdf: gpd.GeoDataFrame
        Input GeoDataFrame.

    Returns
    -------
    None.

    """
    gdf.loc[:, 'geometry'] = gdf.geometry.apply(convert_point_with_nan_coord_to_empty)

# ========================
# Convenience functions of the addition of simple columns
# ========================

def add_integer_column(df: pd.DataFrame, new_column_name="integer_index"):
    """
    Adds a new column to the DataFrame with integers from 0 to len(df)-1.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    new_column_name : str
        Name of the new column. Default value is "integer_index".

    Returns
    -------
    None
        The function modifies the DataFrame in place.
    """
    df[new_column_name] = range(len(df))

def add_random_integer_column(df: pd.DataFrame, colname="random_index"):
    """
    Adds a new column to the DataFrame with integers from 0 to len(df)-1
    in a random order.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    colname : str
        Name of the new column. Default value is "random_index".

    Returns
    -------
    None
        The function modifies the DataFrame in place.
    """
    df[colname] = np.random.permutation(len(df))

# ========================
# Convenience function of the addition of columns with time information
# ========================

def add_times_columns(df, nanoseconds, utc=True):
    """
    Adds timestamp columns to a DataFrame using pandas functionality
    from an array (or iterable) with float values in nanoseconds.
    
    The new columns are 
        "timestamps" generated from pd.to_datetime, 
        "times" with float values in seconds.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    nanoseconds : np.ndarray
        Float array with len(df) time values in nanoseconds.
    utc : bool
        Keyword argument to be used in pd.to_datetime. Should be 
        True for UTC nanoseconds. 

    Returns
    -------
    None
        The function modifies the DataFrame in place.
    """
    
    df["timestamps"] = pd.to_datetime(nanoseconds, utc=utc)
    df["times"] = [ts.timestamp() for ts in df["timestamps"]]



if __name__ == '__main__':
    pass
