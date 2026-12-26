// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGUtils.h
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
 * Parts of current implementation are adapted from an IA generated snippet.
 *
 * Some references:
 * - https://www.kitware.com/hypertreegrid-in-vtk-an-introduction/
 * - https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html
 */
#ifndef KALYPSSO_CORE_HTGUTILS_H_
#define KALYPSSO_CORE_HTGUTILS_H_

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost, DataArrayGhostedBlock<dim, device_t>

#include <kalypsso/utils/config/ConfigMap.h>
#include <kalypsso/core/MeshMap.h>
#include <kalypsso/core/AMRMeshInfo.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>
#include <kalypsso/utils/p4est/p4est_wrapper.h>

#ifdef KALYPSSO_CORE_USE_HDF5
#  include <highfive/H5File.hpp>
#  include <highfive/H5DataSet.hpp>
#  include <highfive/H5DataSpace.hpp>
#  include <highfive/H5PropertyList.hpp>
#endif // KALYPSSO_CORE_USE_HDF5

namespace kalypsso
{

namespace core
{

/**
 * \struct HTGSkeleton
 *
 * This class gather main octree-related metadata to be refresh after a AMR cycle.
 * Metadata are computed and stored on host.
 *
 */
template <size_t dim, typename device_t>
struct HTGSkeleton
{
  //! P4est brick connectivity sizes (number of trees for each direction)
  brick_size_t<dim> brick_sizes;

  //! Base-2 logarithm of block size (assumed to be a power of 2)
  int log2_block_size;

  //! Total local number of leaves (for current MPI task)
  size_t total_local_leaves = 0;

  //! Total number of cells in HyperTreeGrid
  size_t total_htg_cells = 0;

  //! Array of tree linearized tree indexes (brick connectivity).
  //! Array size is the MPI local number of trees
  //!
  //! \note these indexes are different from the p4est brick connectivity indexes as p4est using
  //! Moton ordering for enumerating trees
  std::vector<int64_t> tree_ids;

  //! Array of maximum AMR level, one value per tree.
  //! Array size is the MPI local number of trees
  std::vector<int64_t> depth_per_tree;

  //! number of (leaf or non-leaf) cells per depth (aka level)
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

template <size_t dim>
KOKKOS_INLINE_FUNCTION uint32_t
morton_encode(const Kokkos::Array<int32_t, dim> & coords, int log2_block_size)
{
  uint32_t code = 0;
  for (int bit = 0; bit < log2_block_size; ++bit)
  {
    for (size_t d = 0; d < dim; ++d)
    {
      code |= (static_cast<uint32_t>((coords[d] >> bit) & 1) << (dim * bit + d));
    }
  }
  return code;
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
  bool                                is_first_leaf_of_block;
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
   * The returned vector is sized upon the total number of (leaf and non-leaf) nodes.
   * Only the values at leaf node (taken from the input DataArrayBlock) are filled; non-leaf nodes
   * at set to zero. Non-leaf node could be filled by averaging children nodes data; this must be
   * done afterwards (to be implemented). Filling the non-leaf nodes may require additional MPI
   * communications as parent nodes may be common to children living it different MPI sub-domains.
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

  /**
   * Extract a data array in HTG BFS format (sized upon the total number of leaf and non-lead nodes)
   * where only the leaf nodes are populated with the AMR level.
   *
   * \param[in] skel HTG skeleton.
   * \param[in] mesh_map a MeshMap object to get access to AMR keys array.
   */
  static std::vector<double>
  extract_leaf_levels_to_htg_bfs(HTGSkeleton<dim, device_t> const & skel,
                                 MeshMap<dim, device_t> const &     mesh_map,
                                 size_t                             block_size);

}; // struct HTGUtils

// explicit template instantiation
extern template struct HTGUtils<2, kalypsso::DefaultDevice>;
extern template struct HTGUtils<3, kalypsso::DefaultDevice>;


#ifdef KALYPSSO_CORE_USE_HDF5
// =========================================================================================
// HDF5 utils
// =========================================================================================


// =========================================================================================
// =========================================================================================
template <typename T>
void
write_h5_serial(HighFive::Group &                   group,
                std::string const &                 name,
                std::vector<T> const &              data,
                HighFive::DataTransferProps const & xfer_props = HighFive::DataTransferProps())
{
  HighFive::DataSpace filespace({ data.size() });
  HighFive::DataSet   dataset = group.createDataSet<T>(name, filespace);

  dataset.write(data, xfer_props);
}

#  ifdef KALYPSSO_CORE_USE_MPI
// =========================================================================================
// =========================================================================================
template <typename T>
void
write_h5_parallel(HighFive::Group &                   group,
                  std::string const &                 name,
                  std::vector<T> const &              data,
                  HighFive::DataTransferProps const & xfer_props,
                  MPI_Comm                            comm)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  size_t local_count = data.size();
  size_t global_count = 0;
  size_t offset = 0;

  MPI_Allreduce(&local_count, &global_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
  MPI_Exscan(&local_count, &offset, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
  if (rank == 0)
  {
    offset = 0;
  }

  // Global DataSpace creation
  HighFive::DataSpace filespace({ global_count });

  // DataSet creation
  HighFive::DataSet dataset = group.createDataSet<T>(name, filespace);

  // hyperslab selection and write
  dataset.select({ offset }, { local_count }).write(data, xfer_props);

} // write_h5_parallel
#  endif // KALYPSSO_CORE_USE_MPI

// =========================================================================================
// =========================================================================================
template <size_t dim, typename device_t>
void
write_vtkhdf_metadata_from_skeleton(
  std::string const &                                              filename,
  HTGSkeleton<dim, device_t> const &                               skel,
  std::vector<std::pair<std::string, std::vector<double>>> const & cell_fields
#  ifdef KALYPSSO_CORE_USE_MPI
  ,
  MPI_Comm comm
#  endif
)
{
  // 1. open file with MPI-IO
  HighFive::FileAccessProps fapl;
#  ifdef KALYPSSO_CORE_USE_MPI
  fapl.add(HighFive::MPIOFileAccess{ comm, MPI_INFO_NULL });
  fapl.add(HighFive::MPIOCollectiveMetadata{});
#  endif // KALYPSSO_CORE_USE_MPI

  HighFive::File file(filename, HighFive::File::Truncate, fapl);

  // 2. Configuration of collective IO operations
#  ifdef KALYPSSO_CORE_USE_MPI
  HighFive::DataTransferProps xfer_props;
  xfer_props.add(HighFive::UseCollectiveIO{});
#  endif // KALYPSSO_CORE_USE_MPI

  HighFive::Group root_group = file.createGroup("/VTKHDF");
  root_group.createAttribute("Version", std::vector<int64_t>{ 2, 4 });
  root_group.createAttribute<std::string>("Type", "HyperTreeGrid");
  root_group.createAttribute<int64_t>("BranchFactor", 2);
  root_group.createAttribute<int64_t>("TransposedRootIndexing", 0);


  if constexpr (dim == 2)
  {
    root_group.createAttribute(
      "Dimensions", std::vector<int64_t>{ skel.brick_sizes[IX] + 1, skel.brick_sizes[IY] + 1, 1 });

    std::vector<double> x_coords(skel.brick_sizes[IX] + 1);
    std::vector<double> y_coords(skel.brick_sizes[IY] + 1);
    std::vector<double> z_coords{ 0.0 };
    for (int i = 0; i <= skel.brick_sizes[IX]; ++i)
      x_coords[i] = static_cast<double>(i);
    for (int j = 0; j <= skel.brick_sizes[IY]; ++j)
      y_coords[j] = static_cast<double>(j);

#  ifdef KALYPSSO_CORE_USE_MPI
    write_h5_parallel<double>(root_group, "XCoordinates", x_coords, xfer_props, comm);
    write_h5_parallel<double>(root_group, "YCoordinates", y_coords, xfer_props, comm);
    write_h5_parallel<double>(root_group, "ZCoordinates", z_coords, xfer_props, comm);
#  else
    write_h5_serial<double>(root_group, "XCoordinates", x_coords);
    write_h5_serial<double>(root_group, "YCoordinates", y_coords);
    write_h5_serial<double>(root_group, "ZCoordinates", z_coords);
#  endif // KALYPSSO_CORE_USE_MPI
  }
  else if constexpr (dim == 3)
  {
    root_group.createAttribute("Dimensions",
                               std::vector<int64_t>{ skel.brick_sizes[IX] + 1,
                                                     skel.brick_sizes[IY] + 1,
                                                     skel.brick_sizes[IZ] + 1 });

    std::vector<double> x_coords(skel.brick_sizes[IX] + 1);
    std::vector<double> y_coords(skel.brick_sizes[IY] + 1);
    std::vector<double> z_coords(skel.brick_sizes[IZ] + 1);
    for (int i = 0; i <= skel.brick_sizes[IX]; ++i)
      x_coords[i] = static_cast<double>(i);
    for (int j = 0; j <= skel.brick_sizes[IY]; ++j)
      y_coords[j] = static_cast<double>(j);
    for (int k = 0; k <= skel.brick_sizes[IZ]; ++k)
      z_coords[k] = static_cast<double>(k);

#  ifdef KALYPSSO_CORE_USE_MPI
    write_h5_parallel<double>(root_group, "XCoordinates", x_coords, xfer_props, comm);
    write_h5_parallel<double>(root_group, "YCoordinates", y_coords, xfer_props, comm);
    write_h5_parallel<double>(root_group, "ZCoordinates", z_coords, xfer_props, comm);
#  else
    write_h5_serial<double>(root_group, "XCoordinates", x_coords);
    write_h5_serial<double>(root_group, "YCoordinates", y_coords);
    write_h5_serial<double>(root_group, "ZCoordinates", z_coords);
#  endif // KALYPSSO_CORE_USE_MPI
  }

  std::vector<int64_t> local_num_trees = { static_cast<int64_t>(skel.tree_ids.size()) };
  std::vector<int64_t> local_num_depths = { static_cast<int64_t>(skel.cells_per_depth.size()) };
  std::vector<int64_t> local_num_cells = { static_cast<int64_t>(skel.total_htg_cells) };
  std::vector<int64_t> local_desc_size = { skel.descriptors_num_bits };

#  ifdef KALYPSSO_CORE_USE_MPI
  write_h5_parallel<int64_t>(root_group, "NumberOfTrees", local_num_trees, xfer_props, comm);
  write_h5_parallel<int64_t>(root_group, "NumberOfDepths", local_num_depths, xfer_props, comm);
  write_h5_parallel<int64_t>(root_group, "NumberOfCells", local_num_cells, xfer_props, comm);
  write_h5_parallel<int64_t>(root_group, "DescriptorsSize", local_desc_size, xfer_props, comm);

  write_h5_parallel<int64_t>(root_group, "TreeIds", skel.tree_ids, xfer_props, comm);
  write_h5_parallel<int64_t>(root_group, "DepthPerTree", skel.depth_per_tree, xfer_props, comm);
  write_h5_parallel<int64_t>(
    root_group, "NumberOfCellsPerTreeDepth", skel.cells_per_depth, xfer_props, comm);
  write_h5_parallel<uint8_t>(root_group, "Descriptors", skel.descriptors_packed, xfer_props, comm);
  write_h5_parallel<uint8_t>(root_group, "Mask", skel.mask_packed, xfer_props, comm);

  HighFive::Group cell_data_group = root_group.createGroup("CellData");
  for (const auto & field : cell_fields)
  {
    write_h5_parallel<double>(cell_data_group, field.first, field.second, xfer_props, comm);
  }
#  else
  write_h5_serial<int64_t>(root_group, "NumberOfTrees", local_num_trees);
  write_h5_serial<int64_t>(root_group, "NumberOfDepths", local_num_depths);
  write_h5_serial<int64_t>(root_group, "NumberOfCells", local_num_cells);
  write_h5_serial<int64_t>(root_group, "DescriptorsSize", local_desc_size);

  write_h5_serial<int64_t>(root_group, "TreeIds", skel.tree_ids);
  write_h5_serial<int64_t>(root_group, "DepthPerTree", skel.depth_per_tree);
  write_h5_serial<int64_t>(root_group, "NumberOfCellsPerTreeDepth", skel.cells_per_depth);
  write_h5_serial<uint8_t>(root_group, "Descriptors", skel.descriptors_packed);
  write_h5_serial<uint8_t>(root_group, "Mask", skel.mask_packed);

  HighFive::Group cell_data_group = root_group.createGroup("CellData");
  for (const auto & field : cell_fields)
  {
    write_h5_serial<double>(cell_data_group, field.first, field.second);
  }
#  endif // KALYPSSO_CORE_USE_MPI

} // write_vtkhdf_metadata_from_skeleton

#endif // KALYPSSO_CORE_USE_HDF5

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_HTGUTILS_H_
