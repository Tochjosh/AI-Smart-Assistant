from multiprocessing import Pool, cpu_count
import laspy
import numpy as np
import open3d as o3d


class Lidar:
    def __init__(
        self,
        las_file_path,
        points_len_threshold=50000000,
        voxel_size=0.5,
        write_path=None,
    ):
        self.las_file_path = las_file_path
        self.points_len_threshold = points_len_threshold
        self.voxel_size = voxel_size
        self.write_path = write_path
        self.las = None
        self.classifications = None
        self.read_las()

    def read_las(self):
        self.las = laspy.read(self.las_file_path)
        self.classifications = np.unique(self.las.classification)
        if len(self.las.x) > self.points_len_threshold:
            print(
                f"Las {len(self.las.x)} data points length exceeds the set "
                f"{self.points_len_threshold} threshold. Downsampling to {self.voxel_size} voxel size..."
            )
            self.voxel_downsample_las()

    def extract_classification_mask(self, classification: int):
        # apply mask and get the coordinate of the filtered dataset
        if (
            self.classifications is not None
            and classification in self.classifications
        ):
            mask = self.las.classification == classification
            return mask
        else:
            raise ValueError(
                f"Classification {classification} not found in the LAS file."
            )

    def extract_points(self, mask):
        return np.column_stack(
            (self.las.x[mask], self.las.y[mask], self.las.z[mask])
        )

    @staticmethod
    def _process_chunk(args):
        x_coords, y_coords, z_coords, voxel_size, mask = args
        ix = np.floor(x_coords[mask] / voxel_size).astype(np.int64)
        iy = np.floor(y_coords[mask] / voxel_size).astype(np.int64)
        iz = np.floor(z_coords[mask] / voxel_size).astype(np.int64)

        voxels = np.vstack((ix, iy, iz)).T
        _, unique_indices = np.unique(voxels, axis=0, return_index=True)
        return np.where(mask)[0][unique_indices]  # Return global indices

    def voxel_downsample_las(self):
        """
        Parallel voxel downsampling using spatial chunking

        Returns:
            laspy.LasData: Downsampled LAS object.
        """
        n_jobs = max(1, cpu_count() - 1)

        # Extract numpy arrays (these can be serialized)
        x_coords = np.array(self.las.x)
        y_coords = np.array(self.las.y)
        z_coords = np.array(self.las.z)

        # Create spatial chunks by splitting along X axis
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        edges = np.linspace(x_min, x_max, n_jobs + 1)
        masks = [
            (x_coords >= edges[i]) & (x_coords < edges[i + 1])
            for i in range(n_jobs)
        ]

        with Pool(n_jobs) as pool:
            results = pool.map(
                self._process_chunk,
                [
                    (x_coords, y_coords, z_coords, self.voxel_size, mask)
                    for mask in masks
                ],
            )

        unique_indices = np.unique(np.concatenate(results))

        # Build downsampled LAS
        las_down = laspy.create(
            point_format=self.las.header.point_format,
            file_version=self.las.header.version,
        )
        for dim in self.las.point_format.dimension_names:
            setattr(las_down, dim, getattr(self.las, dim)[unique_indices])

        print(f"Voxel-downsampled points: {len(las_down.x)}")
        if self.write_path:
            las_down.write(self.write_path)
            print(f"Downsampled LAS written to: {self.write_path}")
        self.las = las_down


def visualize(points: np.ndarray, colors: np.ndarray = None) -> None:
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(points)

    if colors is not None:
        pcd_o3d.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd_o3d])


if __name__ == "__main__":
    lidar = Lidar(
        "/Users/demonjosh/Desktop/capstone-project/DroneLidarDataset/Arxeia_LAS_AGISOFT.las"
    )
    visualize(lidar.extract_points(lidar.extract_classification_mask(2)))
