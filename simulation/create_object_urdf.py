# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Generate URDF files for GRAB objects from PLY meshes.

This script converts PLY mesh files from the GRAB dataset into URDF format
that can be loaded by RaiSim for physics simulation.
"""
import os
import argparse
import numpy as np

try:
    import trimesh
except ImportError:
    print("Please install trimesh: pip install trimesh")
    trimesh = None


def create_object_urdf(
    mesh_path: str,
    output_dir: str,
    object_name: str = None,
    mass: float = 0.5,
    scale: float = 1.0,
) -> str:
    """
    Create URDF file for an object from PLY mesh.

    Args:
        mesh_path: Path to PLY mesh file
        output_dir: Directory to save URDF and mesh
        object_name: Name for the object (default: filename)
        mass: Object mass in kg
        scale: Mesh scale factor

    Returns:
        Path to generated URDF file
    """
    if trimesh is None:
        raise ImportError("trimesh is required: pip install trimesh")

    if object_name is None:
        object_name = os.path.splitext(os.path.basename(mesh_path))[0]

    # Load mesh to compute inertia
    mesh = trimesh.load(mesh_path)

    # Apply scale if needed
    if scale != 1.0:
        mesh.apply_scale(scale)

    # Compute inertia tensor (assuming uniform density)
    # trimesh computes this assuming density=1, so we scale by mass
    if hasattr(mesh, 'moment_inertia'):
        inertia = mesh.moment_inertia * mass / mesh.mass if mesh.mass > 0 else np.eye(3) * 0.001
    else:
        # Fallback for simple shapes
        inertia = np.eye(3) * 0.001

    # Get center of mass
    if hasattr(mesh, 'center_mass'):
        center_mass = mesh.center_mass
    else:
        center_mass = mesh.centroid

    # Create output directory
    obj_dir = os.path.join(output_dir, object_name)
    os.makedirs(obj_dir, exist_ok=True)

    # Export mesh to OBJ format (more compatible with RaiSim)
    obj_mesh_path = os.path.join(obj_dir, f"{object_name}.obj")
    mesh.export(obj_mesh_path)

    # Also keep a copy of the original PLY for visualization
    ply_mesh_path = os.path.join(obj_dir, f"{object_name}.ply")
    mesh.export(ply_mesh_path)

    # Generate URDF
    urdf_content = f'''<?xml version="1.0" ?>
<robot name="{object_name}">
  <material name="object_color">
    <color rgba="0.8 0.6 0.4 1.0"/>
  </material>

  <link name="base_link">
    <inertial>
      <origin xyz="{center_mass[0]:.6f} {center_mass[1]:.6f} {center_mass[2]:.6f}" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia
        ixx="{inertia[0,0]:.6f}" ixy="{inertia[0,1]:.6f}" ixz="{inertia[0,2]:.6f}"
        iyy="{inertia[1,1]:.6f}" iyz="{inertia[1,2]:.6f}"
        izz="{inertia[2,2]:.6f}"/>
    </inertial>
    <visual>
      <geometry>
        <mesh filename="{object_name}.obj" scale="1 1 1"/>
      </geometry>
      <material name="object_color"/>
    </visual>
    <collision>
      <geometry>
        <mesh filename="{object_name}.obj" scale="1 1 1"/>
      </geometry>
    </collision>
  </link>
</robot>
'''

    urdf_path = os.path.join(obj_dir, f"{object_name}.urdf")
    with open(urdf_path, 'w') as f:
        f.write(urdf_content)

    # Save mesh info
    info_path = os.path.join(obj_dir, "mesh_info.txt")
    with open(info_path, 'w') as f:
        f.write(f"Object: {object_name}\n")
        f.write(f"Source: {mesh_path}\n")
        f.write(f"Mass: {mass} kg\n")
        f.write(f"Scale: {scale}\n")
        f.write(f"Bounds: {mesh.bounds.tolist()}\n")
        f.write(f"Extents: {mesh.extents.tolist()}\n")
        f.write(f"Center of mass: {center_mass.tolist()}\n")

    print(f"Created URDF: {urdf_path}")
    return urdf_path


def convert_all_grab_objects(
    grab_meshes_dir: str = "assets/contact_meshes",
    output_dir: str = "assets/object_urdfs",
    mass: float = 0.5,
):
    """
    Convert all GRAB object meshes to URDF format.

    Args:
        grab_meshes_dir: Directory containing PLY mesh files
        output_dir: Output directory for URDFs
        mass: Default mass for all objects (kg)
    """
    import glob

    os.makedirs(output_dir, exist_ok=True)

    # Find all PLY files
    mesh_files = glob.glob(os.path.join(grab_meshes_dir, "*.ply"))
    print(f"Found {len(mesh_files)} mesh files in {grab_meshes_dir}")

    success_count = 0
    failed_objects = []

    for mesh_path in sorted(mesh_files):
        object_name = os.path.splitext(os.path.basename(mesh_path))[0]
        try:
            create_object_urdf(mesh_path, output_dir, mass=mass)
            success_count += 1
        except Exception as e:
            print(f"Failed to convert {object_name}: {e}")
            failed_objects.append(object_name)

    print(f"\nConversion complete:")
    print(f"  Success: {success_count}/{len(mesh_files)}")
    if failed_objects:
        print(f"  Failed: {failed_objects}")


def main():
    parser = argparse.ArgumentParser(description='Convert GRAB meshes to URDF')
    parser.add_argument('--input_dir', type=str, default='assets/contact_meshes',
                        help='Directory containing PLY mesh files')
    parser.add_argument('--output_dir', type=str, default='assets/object_urdfs',
                        help='Output directory for URDFs')
    parser.add_argument('--mass', type=float, default=0.5,
                        help='Default mass for objects (kg)')
    parser.add_argument('--single', type=str, default=None,
                        help='Convert a single mesh file')
    args = parser.parse_args()

    if args.single:
        # Convert single file
        create_object_urdf(args.single, args.output_dir, mass=args.mass)
    else:
        # Convert all files
        convert_all_grab_objects(args.input_dir, args.output_dir, args.mass)


if __name__ == "__main__":
    main()
