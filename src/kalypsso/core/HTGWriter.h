// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGWriter.h
 *
 * HTG is acronym for HyperTreeeGrid, a specialized data structure used in VTK/Paraview to represent
 * tree-based AMR grids. Here we provide a writer using the VTKHDF file format to dump kalypsso
 * cell-center data into HTG.
 *
 * Current limitations:
 * - only support p4est's brick connectivity
 * - block sizes must be power of 2
 * - face-center data are not supported
 *
 * Parts of current implementation are adapted from an IA generated snipet.
 *
 * Some references:
 * - https://www.kitware.com/hypertreegrid-in-vtk-an-introduction/
 * - https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html
 */
#ifndef KALYPSSO_CORE_HTGWRITER_H_
#define KALYPSSO_CORE_HTGWRITER_H_

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost, DataArrayGhostedBlock<dim, device_t>

#include <kalypsso/utils/config/ConfigMap.h>
#include <kalypsso/core/MeshMap.h>
#include <kalypsso/core/AMRMeshInfo.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>
#include <kalypsso/utils/p4est/p4est_wrapper.h>
#ifdef KALYPSSO_CORE_USE_HDF5
#  include <hdf5.h>
#endif // KALYPSSO_CORE_USE_HDF5

namespace kalypsso
{

namespace core
{

/**
 * \struct HTGSkeleton
 *
 * This class gather main octree-related metadata to be refresh after a AMR cycle.
 */
template <size_t dim, typename device_t>
struct HTGSkeleton
{
  //! p4est brick connectivty sizes (number of trees for each direction)
  Kokkos::Array<int, dim> brick_sizes;

  //! base-2 logarithm of block size
  int log2_block_size;

  //! total local number of leaves (for current MPI task)
  size_t total_local_leaves = 0;

  //! total number of cells in HyperTreeGrid
  size_t total_htg_cells = 0;

  // Host VTKHDF metadata ready for writing
  std::vector<int64_t> tree_ids;
  std::vector<int64_t> depth_per_tree;
  std::vector<int64_t> cells_per_depth;
  std::vector<uint8_t> descriptors_packed;
  int64_t              descriptors_num_bits = 0;
  std::vector<uint8_t> mask_packed;

  //! Device indirection table.
  //! For each AMR leaf in (0 .. total_local_leaves - 1) provides
  //! the exact address of the beginning of the N^dim cells in the VTKHDF flat buffer
  Kokkos::View<size_t *, device_t> device_leaf_offsets;
};

//! Packing bits, MSB-first (8 bits per bytes).
//! Use for computing HTG packed descriptor
std::vector<uint8_t>
pack_bits_msb(const std::vector<uint8_t> & bits);

/**
 * \brief Morton encode a cell index (identifying a cell inside a block).
 *
 * Convert (ix, iy) in [0, 2^k - 1]^2 into a Z-order index index in [0, 4^k - 1]
 *
 * \param[in] ix cell coordinate along X axis
 * \param[in] iy cell coordinate along Y axis
 * \param[in] k base-2 log of block size
 */
KOKKOS_INLINE_FUNCTION
uint32_t
morton_encode_2d(int ix, int iy, int k)
{
  uint32_t morton = 0;
  for (int bit = 0; bit < k; ++bit)
  {
    morton |= (static_cast<uint32_t>((ix >> bit) & 1) << (2 * bit));
    morton |= (static_cast<uint32_t>((iy >> bit) & 1) << (2 * bit + 1));
  }
  return morton;
}

/**
 * \brief Morton encode a cell index (identifying a cell inside a block).
 *
 * Convert (ix, iy, iz) in [0, 2^k - 1]^3 into a Z-order index index in [0, 8^k - 1]
 *
 * \param[in] ix cell coordinate along X axis
 * \param[in] iy cell coordinate along Y axis
 * \param[in] iz cell coordinate along Z axis
 * \param[in] k base-2 log of block size
 */
KOKKOS_INLINE_FUNCTION
uint32_t
morton_encode_3d(int ix, int iy, int iz, int k)
{
  uint32_t morton = 0;
  for (int bit = 0; bit < k; ++bit)
  {
    morton |= (static_cast<uint32_t>((ix >> bit) & 1) << (3 * bit));
    morton |= (static_cast<uint32_t>((iy >> bit) & 1) << (3 * bit + 1));
    morton |= (static_cast<uint32_t>((iz >> bit) & 1) << (3 * bit + 2));
  }
  return morton;
}

KOKKOS_INLINE_FUNCTION
uint32_t
morton_encode(Kokkos::Array<uint32_t, 2> const & ijk, int k)
{
  return morton_encode_2d(static_cast<int>(ijk[IX]), static_cast<int>(ijk[IY]), k);
}

KOKKOS_INLINE_FUNCTION
uint32_t
morton_encode(Kokkos::Array<uint32_t, 3> const & ijk, int k)
{
  return morton_encode_3d(
    static_cast<int>(ijk[IX]), static_cast<int>(ijk[IY]), static_cast<int>(ijk[IZ]), k);
}

/**
 * \struct SubdividedNode
 */
template <size_t dim>
struct SubdividedNode
{
  bool                                is_block_internal;
  Kokkos::Array<p4est::qcoord_t, dim> xyz;
  size_t                              global_leaf_idx;
  int                                 sub_level;
};

/**
 *
 */
template <size_t dim, typename device_t>
struct HTGUtils
{
  using forest_t = typename p4est::Wrapper<dim>::forest_t;
  using tree_t = typename p4est::Wrapper<dim>::tree_t;
  using quadrant_t = typename p4est::Wrapper<dim>::quadrant_t;

  /**
   * \brief build a HyperTreeGrid skeleton and deep copy offset table on device
   */
  static HTGSkeleton<dim, device_t>
  build_htg_skeleton(forest_t * forest, brick_size_t<dim> const & brick_sizes, int log2_block_size);

  /**
   * Extract a linearized view from a device DataArrayBlock into a host std::vector.
   * It also reorder data using Morton order inside block of cells.
   *
   * \param[in] skel HTG skeleton
   * \param[in] data a DataArrayBlock
   * \param[in] i_var variable index to idnetify which scalar field to extract
   *
   * \note the DataArrayBlock must have power of 2 block sizes
   */
  static std::vector<double>
  extract_field_to_htg_bfs(HTGSkeleton<dim, device_t> const &            skel,
                           DataArrayBlock<dim, real_t, device_t> const & data,
                           int                                           i_var);

}; // struct HTGUtils


#ifdef KALYPSSO_CORE_USE_HDF5
// =========================================================================================
// HDF5 utils
// =========================================================================================
void
write_h5_parallel_raw(hid_t        loc_id,
                      const char * name,
                      hid_t        h5_type,
                      const void * data_ptr,
                      hsize_t      local_count,
                      hid_t        xfer_plist,
                      MPI_Comm     comm);

void
write_h5_parallel_int64(hid_t                        loc_id,
                        const char *                 name,
                        const std::vector<int64_t> & data,
                        hid_t                        xfer,
                        MPI_Comm                     comm);

void
write_h5_parallel_uint8(hid_t                        loc_id,
                        const char *                 name,
                        const std::vector<uint8_t> & data,
                        hid_t                        xfer,
                        MPI_Comm                     comm);

void
write_h5_parallel_double(hid_t                       loc_id,
                         const char *                name,
                         const std::vector<double> & data,
                         hid_t                       xfer,
                         MPI_Comm                    comm);

void
write_h5_attr_int64_array(hid_t obj_id, const char * name, const std::vector<int64_t> & vals);

void
write_h5_attr_scalar_int64(hid_t obj_id, const char * name, int64_t val);

void
write_h5_attr_string(hid_t obj_id, const char * name, const std::string & str);

// =========================================================================================
// =========================================================================================
template <size_t dim, typename device_t>
void
write_vtkhdf_metadata_from_skeleton(
  std::string const &                                              filename,
  HTGSkeleton<dim, device_t> const &                               skel,
  std::vector<std::pair<std::string, std::vector<double>>> const & cell_fields,
  MPI_Comm                                                         comm)
{
  hid_t fapl_id = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_fapl_mpio(fapl_id, comm, MPI_INFO_NULL);
  hid_t file_id = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl_id);
  H5Pclose(fapl_id);

  hid_t xfer_plist = H5Pcreate(H5P_DATASET_XFER);
  H5Pset_dxpl_mpio(xfer_plist, H5FD_MPIO_COLLECTIVE);

  hid_t root_group = H5Gcreate2(file_id, "/VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  write_h5_attr_int64_array(root_group, "Version", { 2, 4 });
  write_h5_attr_string(root_group, "Type", "HyperTreeGrid");
  write_h5_attr_scalar_int64(root_group, "BranchFactor", 2);
  write_h5_attr_scalar_int64(root_group, "TransposedRootIndexing", 0);
  write_h5_attr_int64_array(root_group, "Dimensions", { skel.nx + 1, skel.ny + 1, skel.nz + 1 });

  std::vector<double> x_coords(skel.nx + 1);
  std::vector<double> y_coords(skel.ny + 1);
  std::vector<double> z_coords(skel.nz + 1);
  for (int i = 0; i <= skel.nx; ++i)
    x_coords[i] = static_cast<double>(i);
  for (int j = 0; j <= skel.ny; ++j)
    y_coords[j] = static_cast<double>(j);
  for (int k = 0; k <= skel.nz; ++k)
    z_coords[k] = static_cast<double>(k);

  write_h5_parallel_double(root_group, "XCoordinates", x_coords, xfer_plist, comm);
  write_h5_parallel_double(root_group, "YCoordinates", y_coords, xfer_plist, comm);
  write_h5_parallel_double(root_group, "ZCoordinates", z_coords, xfer_plist, comm);

  std::vector<int64_t> local_num_trees = { static_cast<int64_t>(skel.tree_ids.size()) };
  std::vector<int64_t> local_num_depths = { static_cast<int64_t>(skel.cells_per_depth.size()) };
  std::vector<int64_t> local_num_cells = { static_cast<int64_t>(skel.total_htg_cells) };
  std::vector<int64_t> local_desc_size = { skel.descriptors_num_bits };

  write_h5_parallel_int64(root_group, "NumberOfTrees", local_num_trees, xfer_plist, comm);
  write_h5_parallel_int64(root_group, "NumberOfDepths", local_num_depths, xfer_plist, comm);
  write_h5_parallel_int64(root_group, "NumberOfCells", local_num_cells, xfer_plist, comm);
  write_h5_parallel_int64(root_group, "DescriptorsSize", local_desc_size, xfer_plist, comm);

  write_h5_parallel_int64(root_group, "TreeIds", skel.tree_ids, xfer_plist, comm);
  write_h5_parallel_int64(root_group, "DepthPerTree", skel.depth_per_tree, xfer_plist, comm);
  write_h5_parallel_int64(
    root_group, "NumberOfCellsPerTreeDepth", skel.cells_per_depth, xfer_plist, comm);
  write_h5_parallel_uint8(root_group, "Descriptors", skel.descriptors_packed, xfer_plist, comm);
  write_h5_parallel_uint8(root_group, "Mask", skel.mask_packed, xfer_plist, comm);

  hid_t cell_data_group = H5Gcreate2(root_group, "CellData", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  for (const auto & field : cell_fields)
  {
    write_h5_parallel_double(cell_data_group, field.first.c_str(), field.second, xfer_plist, comm);
  }
  H5Gclose(cell_data_group);

  H5Gclose(root_group);
  H5Pclose(xfer_plist);
  H5Fclose(file_id);
}

#endif // KALYPSSO_CORE_USE_HDF5

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_HTGWRITER_H_
