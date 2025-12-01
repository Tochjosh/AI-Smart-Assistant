import functools
import os
from typing import Literal
import joblib
import numpy as np
from sklearn.cluster import DBSCAN
import json
from matplotlib.path import Path
from scipy.interpolate import griddata
from shapely.geometry import MultiPoint
from lidar import Lidar, visualize


@functools.cache
def load_lidar_cached(las_file_path: str, cache_dir: str = "./cache"):
    """
    Load LiDAR LAS file and cache (x, y, z, classification) arrays to disk.
    """
    os.makedirs(cache_dir, exist_ok=True)
    base_name = os.path.basename(las_file_path).replace(
        f"{".las" if ".las" in las_file_path else ".laz"}", ".pkl"
    )
    cache_path = os.path.join(cache_dir, base_name)

    if os.path.exists(cache_path):
        data = joblib.load(cache_path)
        x, y, z, classification = (
            data["x"],
            data["y"],
            data["z"],
            data["classification"],
        )
    else:
        lidar = Lidar(las_file_path)
        las = lidar.las
        x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
        classification = las.classification
        joblib.dump(
            {"x": x, "y": y, "z": z, "classification": classification},
            cache_path,
            compress=3,
        )
    return x, y, z, classification


def vidualize_lidar_points(
    las_file_path: str, classification_mask: int = Literal[1, 2, 5]
):
    """
    Visualize LiDAR points in 3D.
    """
    x, y, z, classifications = load_lidar_cached(las_file_path)

    if classification_mask not in classifications:
        return (
            f"Classification {classification_mask} not found in the LAS file."
        )

    mask = classifications == classification_mask

    x_class = x[mask]
    y_class = y[mask]
    z_class = z[mask]

    visualize(np.column_stack((x_class, y_class, z_class)))


def compute_mound_height(x, y, z, ground_mask):
    """
    Fit plane to ground points and compute height above ground for non-ground points.
    """
    xg, yg, zg = x[ground_mask], y[ground_mask], z[ground_mask]
    A = np.column_stack((xg, yg, np.ones_like(xg)))
    a, b, c = np.linalg.lstsq(A, zg, rcond=None)[0]

    non_ground_mask = ~ground_mask
    xn, yn, zn = x[non_ground_mask], y[non_ground_mask], z[non_ground_mask]
    height = zn - (a * xn + b * yn + c)

    return xn, yn, zn, height, non_ground_mask


def compute_mound_volume_dsm(xm, ym, zm, dem_grid=None, dem_resolution=0.5):
    """
    Compute mound volume using the DSM (grid-based) approach.
    """
    points = np.column_stack((xm, ym))
    footprint = MultiPoint(points).convex_hull
    x_min, y_min, x_max, y_max = footprint.bounds

    # Create grid
    grid_x, grid_y = np.meshgrid(
        np.arange(x_min, x_max, dem_resolution),
        np.arange(y_min, y_max, dem_resolution),
    )

    # Interpolate mound heights
    grid_z = griddata(
        points=np.column_stack((xm, ym)),
        values=zm,
        xi=(grid_x, grid_y),
        method="linear",
        fill_value=np.nan,
    )

    # Subtract ground DEM if provided
    if dem_grid is not None:
        dem_x, dem_y, dem_z = dem_grid
        dem_interp = griddata(
            points=np.column_stack((dem_x, dem_y)),
            values=dem_z,
            xi=(grid_x, grid_y),
            method="linear",
            fill_value=0,
        )
        grid_z -= dem_interp

    # Only positive heights
    grid_z[np.isnan(grid_z)] = 0
    grid_z[grid_z < 0] = 0

    cell_area = dem_resolution**2
    volume = np.sum(grid_z) * cell_area
    return float(volume)


def cluster_mounds(
    xm, ym, zm, height_mounds, eps=1.0, min_samples=500, dem_grid=None
):
    """
    Cluster mound points using DBSCAN and extract polygon, bounding box, max height, and volume.
    """
    points = np.column_stack((xm, ym))
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points)

    mounds = []
    for lbl in np.unique(labels):
        if lbl == -1:
            continue
        mask = labels == lbl
        if np.sum(mask) < min_samples:
            continue  # ignore tiny patches
        mound_x, mound_y, mound_z = xm[mask], ym[mask], zm[mask]
        mound_height = height_mounds[mask]

        # Polygon footprint and bounding box
        points_cluster = np.column_stack((mound_x, mound_y))
        polygon = MultiPoint(points_cluster).convex_hull
        polygon_coords = list(polygon.exterior.coords)
        bbox = list(polygon.bounds)

        # Volume
        volume = compute_mound_volume_dsm(
            mound_x, mound_y, mound_z, dem_grid=dem_grid, dem_resolution=1.0
        )

        mounds.append(
            {
                "mound_id": int(lbl),
                "max_height": float(mound_height.max()),
                "bounding_box": bbox,
                "polygon": polygon_coords,
                "volume": volume,
            }
        )

    return mounds, labels


def detect_mounds(
    las_file_path: str,
    min_height: float = 1.0,
    eps: float = 1.0,
    min_samples: int = 1000,
    visualize_3d: bool = False,
    dem_grid=None,
):
    """
    Detect mounds in LiDAR data and return JSON with polygon, bounding box, max_height, volume.
    """
    x, y, z, classification = load_lidar_cached(las_file_path)

    ground_mask = classification == 2
    xn, yn, zn, height, _ = compute_mound_height(x, y, z, ground_mask)

    mound_mask = height > min_height
    if np.sum(mound_mask) == 0:
        return json.dumps([])

    xm, ym, zm = xn[mound_mask], yn[mound_mask], zn[mound_mask]
    height_mounds = height[mound_mask]

    mounds, labels = cluster_mounds(
        xm,
        ym,
        zm,
        height_mounds,
        eps=eps,
        min_samples=min_samples,
        dem_grid=dem_grid,
    )

    if visualize_3d:
        filtered_points = []
        for mound in mounds:
            mask = labels == mound["mound_id"]
            filtered_points.append(
                np.column_stack((xm[mask], ym[mask], zm[mask]))
            )

        if filtered_points:
            colors = np.zeros((len(xm), 3))
            visualize(np.vstack(filtered_points), colors)

    return json.dumps(mounds, indent=4)
    # return mounds


def crop_lidar_area(
    las_file_path: str,
    bounding_box: tuple[float, float, float, float] = None,
    polygon_coords: list[tuple[float, float]] = None,
):
    """
    Crop LiDAR points to a specified area.
    """
    x, y, z, _ = load_lidar_cached(las_file_path)

    if bounding_box:
        x_min, y_min, x_max, y_max = bounding_box
        mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    elif polygon_coords:
        poly_path = Path(polygon_coords)
        points = np.column_stack((x, y))
        mask = poly_path.contains_points(points)
    else:
        raise ValueError(
            "Either bounding_box or polygon_coords must be provided."
        )

    return x[mask], y[mask], z[mask]


if __name__ == "__main__":
    file_path = (
        "/Users/demonjosh/Desktop/capstone-project/TreeDataLidar/als_full.laz"
    )
    # file_path = "Arxeia_LAS_AGISOFT.las"
    # detected_mounds = detect_mounds(file_path, min_height=6, visualize_3d=True)
    # print(len(detected_mounds), detected_mounds)
    # x, y, z = crop_lidar_area(file_path, polygon_coords=[(295.605, 75.477), (286.146, 76.297), (284.481, 77.757), (284.467, 77.773), (284.447, 77.947), (284.458, 77.99), (284.467, 77.996), (286.366, 79.084), (289.21500000000003, 78.899), (292.88800000000003, 78.37), (296.413, 76.029), (296.48900000000003, 75.927), (296.5, 75.89), (296.472, 75.827), (296.261, 75.484), (295.605, 75.477)])
    # print(compute_mound_volume_alpha_shape(x, y, z))
    # colors = np.zeros((len(x), 3))
    # visualize(np.column_stack((x, y, z)))
    # point_matrix = np.column_stack((x, y, z))
    # visualize(point_matrix)
