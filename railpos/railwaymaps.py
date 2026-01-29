"""
| Copyright (c) 2024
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
"""

import os
import numpy as np
import geopandas as gpd
import shapely as shp
import networkx as nx
from shapely.geometry.base import BaseGeometry
from shapely.errors import GEOSException
from typing import Union, List
from collections.abc import Iterable
import logging
logger = logging.getLogger(__name__)
from railpos.helpers import check_iterable_of_ints, check_iterable_of_iterables_of_ints, \
    contains_nan_coordinates, remove_nan_coordinates, get_valid_input_geometries


class RailwayMap:
    """
    Class for handling geometries of a railway network. Provides functionalities to find close tracks to data, to get
    geometry properties of the tracks, to find paths in the railway network that connect track i to track j and to find
    paths in the network given GNSS data (offline positioning).
    Tracks are referred to by integer indices.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        A gpd.GeoDataFrame which contains track geometries and connectivity information.

    Attributes
    ----------
    gdf : gpd.GeoDataFrame
        The gpd.GeoDataFrame containing the track geometries.
    _g_directed_connections : nx.DiGraph
        A directed graph which contains information about connectivity of oriented tracks. Nodes are given by pairs of
        tracks and orientations. Edges are given by valid connections, e.g, (i, 1) is connected to (j, -1) if the end
        of track i is connected to the end of track j.
    spatial_index : shapely.strtree.STRtree
        Spatial index of the geometries in gdf.
    dict_map : dict, optional
        A dictionary with along track information. The keys are integers and correspond to the rows in gdf. 
    dict_map_distance_key : str, optional
        Key to specify the along-track variable in dict_map.
    forbidden_tracks : list, optional
        List with integers that specifies tracks to exclude in certain operations.
    forbidden_connections, optional
        List with pairs of tracks that specify forbidden connections in certain operations.


    """

    # ============================================================
    # Creation
    # ============================================================
    def __init__(self, gdf: gpd.GeoDataFrame):
        """

        Parameters
        ----------
        gdf : gpd.GeoDataFrame
            Must contain the tracks of the railway network as geometries. Must already contain information about the
            connectivity of the tracks, i.e., if a vehicle can enter track i from track j. This information must be
            contained in the columns 'connected_start' and 'connected_end'. If track i is contained in 'connected_start'
            of track j, then track i is connected to the start (first boundary or geom.interpolate(0)) of track j.

        Returns
        -------
        None.

        Raises:
            KeyError: If one of the columns 'connected_start' or 'connected_end' is not contained in geo_df.

        """
        self.gdf = gdf
        self.gdf.reset_index(inplace=True, drop=True)
        self._g_directed_connections = None

        # support for spatial index
        self.spatial_index = shp.strtree.STRtree(self.gdf.geometry)

        # support for map dictionaries
        self.dict_map = None
        self.dict_map_distance_key = None

        # support for forbidden_tracks
        self.forbidden_tracks = None

        # support for forbidden connections
        self.forbidden_connections = None

        if 'connected_end' not in gdf.columns or 'connected_start' not in gdf.columns:
            raise KeyError('Input must contain columns named connected_start and connected_end.')

        # ensure that the connection columns contain lists and not strings
        if isinstance(self.gdf['connected_end'].iloc[0], str):
            self.gdf['connected_end'] = [eval(conn_str) for conn_str in self.gdf['connected_end']]
            self.gdf['connected_start'] = [eval(conn_str) for conn_str in self.gdf['connected_start']]

        # simplify geometries to solve some numerical issues
        for i in self.gdf.index:
            geom = self.gdf.loc[i, 'geometry']
            self.gdf.loc[i, 'geometry'] = shp.simplify(geom, tolerance=0.001)

    @property
    def g_directed_connections(self):
        """
        Returns internal attribute self._g_directed_connections.

        Returns
        -------
        nx.DiGraph
            Directed graph reflecting the navigability in the network. Can be created using
            self.create_graph_directed_connections().

        """
        if self._g_directed_connections is None:
            self._g_directed_connections = self.create_graph_directed_connections()
        return self._g_directed_connections

    @g_directed_connections.setter
    def g_directed_connections(self, g: nx.DiGraph):
        """
        Setter of self._g_directed_connections.

        Parameters
        ----------
        g : nx.DiGraph
            Directed graph reflecting the navigability in the network. Will be used for finding railway paths in the
            network which connect two tracks.

        Returns
        -------
        None.

        """
        if isinstance(g, nx.DiGraph):
            self._g_directed_connections = g


    @classmethod
    def from_geopackage(cls, filename: Union[str, os.PathLike]):
        """
        Read map data from a geopackage and create a RailwayMap object.

        Parameters
        ----------
        filename : str or path-like
            File path for reading the map data.


        Returns
        -------
        RailwayMap
            A RailwayMap created from the file content.

        """
        gdf = gpd.read_file(filename)

        return RailwayMap(gdf)

    # ============================================================
    # Forbidden tracks, forbidden connections
    # ============================================================

    @staticmethod
    def remove_tracks_from_graph(track_list: list, graph: nx.DiGraph):
        """
        Remove nodes which correspond to tracks from a directed graph which reflects navigability in the network.
        The graph contains (track, 1) and (track, -1) as nodes (as created in self.create_graph_directed_connections())

        Parameters
        ----------
        track_list : list
            A list of tracks (integer indices in gdf) which are not wanted in the graph.
        graph : nx.DiGraph
            Graph of railway network navigability.

        Returns
        -------
        None.

        """
        nodes4removal = [(i, 1) for i in track_list]
        nodes4removal.extend([(i, -1) for i in track_list])
        graph.remove_nodes_from(nodes4removal)

    @staticmethod
    def remove_connections_from_graph(conn_list: list, graph: nx.DiGraph):
        """


        Parameters
        ----------
        conn_list : list
            A list of track pairs such that connections from the first track to the second track of a pair have to be
            removed from the navigability graph.
        graph : nx.DiGraph
            Graph from which the edges will be removed.

        Returns
        -------
        None.

        """
        edges4removal = []
        for conn in conn_list:
            edges4removal.append(((conn[0], 1), (conn[1], 1)))
            edges4removal.append(((conn[0], 1), (conn[1], -1)))
            edges4removal.append(((conn[0], -1), (conn[1], 1)))
            edges4removal.append(((conn[0], -1), (conn[1], -1)))
        graph.remove_edges_from(edges4removal)

    def add_forbidden_tracks(self, forbidden_tracks: List[int]):
        """
        Add a list of forbidden tracks (depots etc.) and remove corresponding nodes from
        self.g_directed_connections.

        Parameters
        ----------
        forbidden_tracks : List[int]
            List of forbidden tracks which will be removed from the graph (no railway paths containing those tracks can
            be found).

        Returns
        -------
        None.

        """
        check_iterable_of_ints(forbidden_tracks, "forbidden_tracks")
        self.forbidden_tracks = forbidden_tracks
        self.remove_tracks_from_graph(self.forbidden_tracks, self.g_directed_connections)

    def add_forbidden_connections(self, forbidden_connections: List[List[int]]):
        """
        Add a list of forbidden connections (track id pairs) and remove nodes from self.g_directed_connections.

        Parameters
        ----------
        forbidden_connections : List[List[int]]
            List of forbidden tracks which will be removed from the graph (no railway paths containing those tracks can
            be found).

        Returns
        -------
        None.

        """
        check_iterable_of_iterables_of_ints(forbidden_connections, "forbidden_connections")
        self.forbidden_connections = forbidden_connections
        self.remove_connections_from_graph(self.forbidden_connections, self.g_directed_connections)

    # ============================================================
    # Export
    # ============================================================
    def to_geopackage(self, filename: Union[str, os.PathLike], cols_to_convert=None):
        """


        Parameters
        ----------
        filename : str or path-like
            File path for saving the map data.
        cols_to_convert : list, optional
            List of column names that will be converted to a string. If None, will be set to
            ["connected_start", "connected_end"]. The default is None.

        Returns
        -------
        None.

        """
        if cols_to_convert is None:
            cols_to_convert = ["connected_start", "connected_end"]
        tmp = self.gdf.copy()
        for col in cols_to_convert:
            tmp.loc[:, col] = [repr(val) for val in tmp[col]]
        tmp.to_file(filename, driver="GPKG")

    # ============================================================
    # Consistency checks
    # ============================================================
    def check_connection_symmetry(self):
        """
        Check the connections in the gpd.GeoDataFrame of the railway network.
        If track B is listed in the connections to track A, then A must be listed in the connections of track B.

        Returns
        -------
        symmetry_flag : bool
            If True, connection symmetry is given.

        """
        symmetry_flag = True

        # check connections
        for i in range(len(self.gdf)):
            connected_to_i = self.gdf['connected_start'].iloc[i] + self.gdf['connected_end'].iloc[i]

            for j in connected_to_i:
                connected_to_j = self.gdf['connected_start'].iloc[j] + self.gdf['connected_end'].iloc[j]
                if i not in connected_to_j:
                    symmetry_flag = False

        return symmetry_flag

    # ============================================================
    # Distance computation
    # ============================================================
    def tracks_near_geometry(self, geom: BaseGeometry, distance=100):
        """
        Return the track indices of all tracks that are within a distance to geometry.

        Parameters
        ----------
        geom: BaseGeometry
            Geometry resolved in the same CRS as self.geo_df or list of geometries. A large number of geometries
            can lead to low performance.
        distance: float
            Distance margin for what is considered as near.

        Returns
        -------
        indices_near: np.ndarray
            Integer indices of self.geo_df that are considered near.

        """
        if not isinstance(geom, BaseGeometry):
            raise TypeError('Geometry must be a single BaseGeometry')
        indices_near = (
            self.spatial_index.query(geom, predicate="dwithin", distance=distance) if not contains_nan_coordinates(geom)
            else [])
        return list(indices_near)
    

    def tracks_near_geometries(self, geometries: Union[Iterable[BaseGeometry], gpd.GeoDataFrame, gpd.GeoSeries],
                                distance: float, interpolate: bool = True):
            """
            Return the track indices of all tracks that are within a margin from a geometry set (GeoDataFrame, GeoSeries
            or Iterable).
            Internally calls self.tracks_near_geometry. Mainly thought for point data (GNSS positions).

            Parameters
            ----------
            geometries: Union[Iterable[BaseGeometry], gpd.GeoDataFrame, gpd.GeoSeries]
                GeoDataFrame with the same CRS as self.geo_df or an iterable of geometries in the same coordinate frame.
                Ideally, it contains point data (the geometries are shapely Points).
            distance: float
                Distance margin for what is considered as near.
            interpolate: bool, optional
                Is only applied if the data consists uniquely of point data (and optionally invalid geometries which will be
                removed in the function). If the geometries contain other geometry types, interpolate will be set to False.
                If True, the points are used to create a single LineString.

            Returns
            -------
            indices_near: list
                Integer indices of self.gdf that are considered near.

            """

            if isinstance(geometries, gpd.GeoDataFrame) or isinstance(geometries, gpd.GeoSeries):
                geometries = [geom for geom in geometries.geometry]

            geometries = [remove_nan_coordinates(geom) for geom in geometries if geom is not None]
            geometries = [geom for geom in geometries if not shp.is_empty(geom)]

            if interpolate and len(geometries) > 1:
                try:
                    geom = shp.LineString(geometries)
                    return self.tracks_near_geometry(geom, distance=distance)
                except (TypeError, ValueError, GEOSException):
                    pass

            # simple case: decide for performance reasons
            if 0 < len(geometries) < 25000:
                geom = shp.unary_union([shp.unary_union(geometries[i:i + 2000]) for i in range(0, len(geometries), 2000)])
                indices_near = self.tracks_near_geometry(geom, distance=distance)
            else:
                indices_near = list()
                for geom in geometries:
                    indices_near.extend(self.tracks_near_geometry(geom, distance=distance))
                indices_near = list(set(indices_near))
            return indices_near


    def distances_to_tracks(self, geom: BaseGeometry):
        """
        Get the distances of an input geometry to all tracks of the network.

        Parameters
        ----------
        geom : BaseGeometry

        Returns
        -------
        distances : pd.Series (float)
            Distances to all tracks of the input.

        """
        distances = self.gdf.distance(geom)
        return distances

    def distances_to_tracks_within_margin(self, geom: BaseGeometry, margin=100):
        """
        Get the distances of an input geometry to all tracks of the network which are closer to the geometry than
        margin. Can be much faster than self.distances_to_tracks(geom).

        Parameters
        ----------
        geom : BaseGeometry
            Input geometry for which distances to tracks are calculated.
        margin : float, optional
            Only for tracks within this distance around the geometry distances are calculated. The default is 100.

        Returns
        -------
        distances : pd.Series (float)
            The i-th index corresponds to the distance to the track with index i in self.gdf if the track is closer than
            margin to the input geometry. Otherwise, the value in this index is equal to margin.

        """
        distances = margin*np.ones(len(self.gdf))
        indices = self.tracks_near_geometry(geom, margin)
        distances[indices] = geom.distance(self.gdf.iloc[indices].geometry)
        return distances

    def distance_to_network(self, geom: BaseGeometry):
        """
        Get the distance of a geometry to the railway network, i.e. the minimal distance to any of the tracks.

        Parameters
        ----------
        geom : shapely.geometry.base.BaseGeometry.

        Returns
        -------
        float
            Minimal distance of the input geometry to any of the track geometries.

        """
        _, distances = self.spatial_index.query_nearest(geom, return_distance=True)
        return np.nanmin(distances) if len(distances) > 0 else np.nan

    def closest_track(self, geom: BaseGeometry):
        """
        Get the index of the closest track(s) of the network to a geometry.

        Parameters
        ----------
        geom : shapely.geometry.base.BaseGeometry.

        Returns
        -------
        int
            Track(s) of closest track(s) to the geometry.

        """
        nearest = self.spatial_index.query_nearest(geom, all_matches=True)
        return nearest

    def nr_of_nearby_tracks(self, geom: BaseGeometry, distance: float):
        """
        Calculate the number of tracks of the network which are within distance to the input geometry.

        Parameters
        ----------
        geom : BaseGeometry
            Input geometry.
        distance : float
            Maximal distance to geometry of tracks which are counted.

        Returns
        -------
        int
            Number of tracks of the network which are within distance to the input geometry.

        """
        return len(self.tracks_near_geometry(geom, distance=distance))

    def tracks_with_nearby_boundaries(self, geom: BaseGeometry, distance: float):
        """
        Determine tracks whose boundaries are close (within distance) to the geometry.

        Parameters
        ----------
        geom : BaseGeometry
            Input geometry.
        distance : float
            Allowed distance of geom to the track boundaries.

        Returns
        -------
        close_boundaries : list
            Track indices for which the boundaries are within distance to the input geometry.

        """
        nearby_tracks = self.tracks_near_geometry(geom, distance)
        close_boundaries = self.gdf.iloc[nearby_tracks].boundary.dwithin(geom, distance)
        close_boundaries = list(close_boundaries[close_boundaries == True].index)
        return close_boundaries

    def nr_nearby_boundaries(self, geom: BaseGeometry, distance: float):
        """
        Determine number of tracks whose boundaries are close (within distance) to the geometry.

        Parameters
        ----------
        geom : BaseGeometry
            Input geometry.
        distance : float
            Allowed distance of geom to the track boundaries.

        Returns
        -------
        int
            Number of tracks whose boundaries are close (within distance) to the geometry.

        """
        close_boundaries = self.tracks_with_nearby_boundaries(geom, distance)
        return len(close_boundaries)

    # ============================================================
    # Graph creation
    # ============================================================
    def create_graph_directed_connections(self, tolerance: float = 0.01):
        """
        Create a directed graph whose nodes are pairs of (track identifier, orientation) and edges
        between nodes are present if the tracks are connected and a transition from the first track
        to the second track is possible without stopping (direction change) along the given orientations.
        This means that there is an edge from (track A,
        orientation o_A) to (track B, orientation o_B) if a vehicle that is moving along track A according to o_A
        (orientation = True or 1 means it moves into the direction of increasing track distances) can transit from A
        to B and move there according to o_B without changing the direction (without stopping).
        The graph is used to find valid paths in the railway network from one track to another.

        Parameters
        ----------
        tolerance: float, optional
        Tolerance when determining if track boundaries match. The default is 0.01.

        Returns
        -------
        g_directed_connections.

        """

        g_directed_connections = nx.DiGraph()
        nodes = []
        for track_identifier in range(len(self.gdf)):
            nodes.extend([(track_identifier, 1), (track_identifier, -1)])
        g_directed_connections.add_nodes_from(nodes)

        for track_identifier in range(len(self.gdf)):
            track = self.gdf.geometry.iloc[track_identifier]
            start, end = track.boundary.geoms
            node1 = (track_identifier, 1)
            node2 = (track_identifier, -1)

            connected_to_end = self.gdf.connected_end.iloc[track_identifier]
            for element in connected_to_end:
                conn_track = self.gdf.geometry.iloc[element]
                start2, end2 = conn_track.boundary.geoms

                if end.equals_exact(start2, tolerance):
                    g_directed_connections.add_edge(node1, (element, 1))

                if end.equals_exact(end2, tolerance):
                    g_directed_connections.add_edge(node1, (element, -1))

            connected_to_start = self.gdf.connected_start.iloc[track_identifier]
            for element in connected_to_start:
                conn_track = self.gdf.geometry.iloc[element]
                start2, end2 = conn_track.boundary.geoms

                if start.equals_exact(start2, tolerance):
                    g_directed_connections.add_edge(node2, (element, 1))

                if start.equals_exact(end2, tolerance):
                    g_directed_connections.add_edge(node2, (element, -1))

        return g_directed_connections


    def subgraph_for_tracks(self, track_list: list):
        """
        Get a subgraph of self.G_directed_connections which contains nodes and edges generated from all tracks in
        track_list.

        Parameters
        ----------
        track_list : list
            Tracks for which the subgraph will be generated.

        Returns
        -------
        nx.DiGraph()
            Subgraph containing all nodes and edges generated by the tracks in track_list.

        """
        nodes_area = [(track, 1) for track in track_list]
        nodes_area.extend([(track, -1) for track in track_list])
        return self.g_directed_connections.subgraph(nodes_area)


    # ============================================================
    # Path estimation by graph queries
    # ============================================================


    def find_paths_for_data_points(self, data: Union[Iterable[shp.Point], gpd.GeoDataFrame, gpd.GeoSeries],
                                   distance: float = 30, interpolate: bool = True, cutoff: int = None,
                                   distance_start_end: float = 30):
        """
        Determine all valid paths in the railway network that connect tracks close to the first and the last data point.
        Note that in case the start and end points are in vicinity of each other (in the magnitude of the distance
        parameter), tracks can appear as both, start and end tracks. In this case, paths connecting these tracks
        (including single-track paths) are contained in the output together with their reversed pendant.
        The method is tailored to GNSS data points. The parameter interpolate controls if a LineString is built from
        the points.

        Parameters
        ----------
        data : Iterable of shapely Points, a geopandas.GeoDataFrame or a geopandas.GeoSeries containing point data as
            geometries. Input data for path search (geometries/positions).
        distance : float, optional
            Only tracks within this distance to the (interpolated) data will be considered. The default is 30.
        interpolate : bool, optional
            If True, all tracks within the distance of a shp.LineString built out of the single points will be
            considered. This avoids that connecting tracks are not contained in the subgraph, e.g., if they are short
            and the vehicle moves fast. The default is True.
        cutoff : int, optional
            Maximal length of a railway path (in number of tracks). Avoids large computation times in large networks.
            The default is None.
        distance_start_end : float, optional
            Distance to start and end points in which potential start and end tracks are looked for. The default is 30.


        Returns
        -------
        valid_paths_list : list(list(tuple))
            A list of railway paths that can be used to create a railpos.railwaypaths.RailwayPath object. One path
            element consists of a list of (track, direction)-tuples. Directions in the output are represented by (1,-1).

        """

        nr_input = len(data)
        if isinstance(data, gpd.GeoDataFrame) or isinstance(data, gpd.GeoSeries):
            data = [geom for geom in data.geometry]

        mask, data = get_valid_input_geometries(data)
        if len(data) == 0:
            return []

        if 0 not in mask or nr_input - 1 not in mask:
            logger.warning(f'The start or end geometry is invalid or empty. Paths are only returned for the first and'
                           f'last valid and nonempty geometries.')

        start, end = data[0], data[-1]

        start_tracks = self.tracks_near_geometry(start, distance_start_end)
        end_tracks = self.tracks_near_geometry(end, distance_start_end)

        tracks_for_subgraph = self.tracks_near_geometries(data, distance=distance, interpolate=interpolate)
        tracks_for_subgraph.extend(start_tracks)
        tracks_for_subgraph.extend(end_tracks)
        tracks_for_subgraph = list(set(tracks_for_subgraph))
        subgraph = self.subgraph_for_tracks(tracks_for_subgraph)

        valid_paths_list = list()

        for start_track in start_tracks:
            for end_track in end_tracks:
                valid_paths_temp = self.valid_paths(
                    g=subgraph, start_track=start_track, end_track=end_track, cutoff=cutoff)
                valid_paths_list.extend(valid_paths_temp)

        return valid_paths_list



    @staticmethod
    def valid_paths(g: nx.DiGraph, start_track: int, end_track: int, start_direction=None, cutoff=None):
        """
        Get all valid (railway) paths from a start track to an end track given a graph representing valid connections.

        Parameters
        ----------
        g : nx.DiGraph
            Contains connections as described in create_graph_directed_connections in RailwayMap.
        start_track : int
            The start track of the railway path.
        end_track : int
            The end track of the railway path.
        start_direction : bool or int(+-1), optional
            If this is specified, the orientation of the first track in the path is fixed. The default is None.
        cutoff : int, optional
            Maximal length of a railway path. Avoids large computation times in large networks. The default is None.

        Returns
        -------
        list_valid_paths : list(list(tuple))
                A list of railway paths that can be used to create a railpos.railwaypaths.RailwayPath object. One path
                element consists of a list of (track, direction)-tuples.
                Directions in the output are represented by (1,-1).

        """

        def _valid_paths_for_directions(st_direction, e_direction):
            if (start_track, st_direction) not in g.nodes() or (end_track, e_direction) not in g.nodes():
                return []
            if not nx.has_path(g, (start_track, st_direction), (end_track, e_direction)):
                return []
            return list(nx.all_simple_paths(
                g, (start_track, st_direction),(end_track, e_direction), cutoff=cutoff))

        list_valid_paths = list()
        start_directions = [start_direction] if start_direction in [-1, 1] else [-1, 1] # raise error if not in [-1, 1]?

        for start_direction in start_directions:
            for end_direction in [-1, 1]:
                list_valid_paths.extend(_valid_paths_for_directions(start_direction, end_direction))

        # include single-track paths (not returned by simple paths since there are no loops in the graph)
        if start_track == end_track:
            for start_direction in start_directions:
                list_valid_paths.append([(start_track, start_direction)])

        return list_valid_paths


    # ============================================================
    # Dictionary functions
    # ============================================================
    def add_dict(self, dict_map, distance_key='POSITION'):
        """
        Add a map dictionary for lookup of along-track info.

        Parameters
        ----------
        dict_map : dictionary
            A dictionary with along track information. The keys are integers and correspond to the rows in gdf. 
        distance_key : TYPE, optional
            Key to specify the along-track variable in dict_map. The default is 'POSITION'.

        Returns
        -------
        None.

        """
        self.dict_map = dict_map
        self.dict_map_distance_key = distance_key

    def mapdict_availablequantities(self):
        """
        Returns the available quantities in the self.dict_map dictionary. 

        Returns
        -------
        quantity_list : list
            List of available quantities in the in the self.dict_map dictionary.

        """
        return list(self.dict_map[0].keys())

    def mapdictlookup_dist2quantity(self, dist: float = 0.0, trackinteger: int = 0, quantity_key: str = 'POSITION'):
        """
        Lookup function to query along-track quantities from self.dict_map.

        Parameters
        ----------
        dist : float, optional
            Along-track distance. The default is 0.0.
        trackinteger : int, optional
            Track identifier int. The default is 0.
        quantity_key : str, optional
            Along-track distance key in self.dict_map. The default is 'POSITION'.

        Returns
        -------
        quantity_at_dist : float
            Interpolated along-track quantity at distance dist.

        """

        # clip dist value
        dist_max = self.dict_map[trackinteger][self.dict_map_distance_key][-1]
        dist = np.maximum(0, np.minimum(dist, dist_max)) # faster

        # perform lookup and interpolation
        quantity_at_dist = np.interp(dist, self.dict_map[trackinteger][self.dict_map_distance_key],
                                     self.dict_map[trackinteger][quantity_key])

        return quantity_at_dist

    def mapdictlookup_track2quantity(self, trackinteger: int = 0, quantity_key: str = 'POSITION'):
        """
        Query along-track quantities from self.dict_map.

        Parameters
        ----------
        trackinteger : int, optional
            Track identifier int. The default is 0.
        quantity_key : str, optional
            Along-track distance key in self.dict_map. The default is 'POSITION'.

        Returns
        -------
        quantities : any
            Along-track quantities for the specified track.

        """

        # perform lookup
        quantities = self.dict_map[trackinteger][quantity_key]

        return quantities



if __name__ == '__main__':
    pass
