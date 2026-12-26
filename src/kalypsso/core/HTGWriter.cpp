// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGUWriter.cpp
 */

#include <kalypsso/core/HTGWriter.h>
namespace kalypsso
{

namespace core
{

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
HTGWriter<dim, device_t>::HTGWriter(ParallelEnv const &        par_env,
                                    ConfigMap const &          config_map,
                                    std::shared_ptr<MeshMap_t> mesh_map)
  : m_par_env(par_env)
  , m_config_map(config_map)
  , m_mesh_map(mesh_map)
  , m_basename("")
  , m_write_mesh_info(config_map.getBool("output", "write_mesh_info", false))
  , m_write_tree(config_map.getBool("output", "write_mesh_tree", m_write_mesh_info))
  , m_write_level(config_map.getBool("output", "write_mesh_level", m_write_mesh_info))
  , m_write_rank(config_map.getBool("output", "write_mesh_rank", m_write_mesh_info))
  , m_write_iOct(config_map.getBool("output", "write_iOct", false))
  , m_hdf5_file(nullptr)
  , m_bx(config_map.getInteger("amr", "bx", 1))
  , m_by(config_map.getInteger("amr", "by", 1))
  , m_bz(config_map.getInteger("amr", "bz", 1))
  , m_log2_bx(ilog2(static_cast<uint32_t>(m_bx)))
  , m_htg_skeleton()
{
  if (m_config_map.getBool("output", "htg_enabled", false))
  {
    // block size must be a power of two
    const auto bx = config_map.getInteger("amr", "bx", 8);
    if (!is_power_of_two(bx))
    {
      const std::string err_str("Block size mut be a power of 2 to enable HyperTreeGrid output");
      KALYPSSO_ERROR(err_str.c_str());
      Kokkos::abort(err_str.c_str());
    }
  }
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
HTGWriter<dim, device_t>::~HTGWriter()
{}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
HTGWriter<dim, device_t>::open(std::string basename, std::string outDir)
{
  // build filename
  std::string filename = basename + ".vtkhdf";
  std::string full_path = outDir + "/" + filename;
  m_basename = basename;

  /*
   * create file access property list
   */
  HighFive::FileAccessProps fapl;
#ifdef KALYPSSO_CORE_USE_MPI
  fapl.add(HighFive::MPIOFileAccess{ m_par_env.mpi_comm(), MPI_INFO_NULL });
  // all metadata are written using collective IO
  fapl.add(HighFive::MPIOCollectiveMetadata{});
#endif // KALYPSSO_CORE_USE_MPI

  /*
   * Open parallel HDF5 resources.
   */
  m_hdf5_file = new HighFive::File(full_path, HighFive::File::Truncate, fapl);

  // 2. Configuration of collective IO operations
  HighFive::DataTransferProps xfer_props;
#ifdef KALYPSSO_CORE_USE_MPI
  xfer_props.add(HighFive::UseCollectiveIO{});
#endif

  // add creation date (collectively), creation is initialized in root MPI process (rank 0)
  {
    auto date = get_current_date();

#ifdef KALYPSSO_CORE_USE_MPI
    auto date_size = date.size();
    m_par_env.comm().MPI_Bcast(&date_size, 1, 0);
    if (m_par_env.rank() != 0)
      date.resize(date_size);

    m_par_env.comm().MPI_Bcast(const_cast<char *>(date.data()), static_cast<int>(date_size), 0);
#endif // KALYPSSO_CORE_USE_MPI

    m_hdf5_file->createAttribute<std::string>("creation_date", date);
  }

  // add a group "amr" for storing amr related metadata
  // everything that is needed to reconstruct geometrical mesh information
  {
    auto group = m_hdf5_file->createGroup("amr");
    group.createAttribute("dim", dim);

    std::array<int, dim> block_sizes;
    block_sizes[IX] = m_bx;
    block_sizes[IY] = m_by;
    if constexpr (dim == 3)
      block_sizes[IZ] = m_bz;
    group.createAttribute("block_sizes", block_sizes);

    const auto brick_sizes =
      to_std_array<typename brick_size_t<dim>::value_type, dim>(get_brick_sizes<dim>(m_config_map));
    group.createAttribute("brick_sizes", brick_sizes);

    const auto xyz_min = to_std_array<real_t, dim>(get_xyz_min<dim>(m_config_map));
    group.createAttribute("xyz_min", xyz_min);

    const auto scaling_factor = get_scaling_factor(m_config_map);
    group.createAttribute("scaling_factor", scaling_factor);

    group.createAttribute("level_min", m_config_map.getInteger("amr", "level_min", 0));
    group.createAttribute("level_max", m_config_map.getInteger("amr", "level_max", 0));

    // write level histogram
    {
      const auto level_min = m_config_map.getInteger("amr", "level_min", 0);
      const auto level_max = m_config_map.getInteger("amr", "level_max", 0);

      auto monitor = AMRMeshMonitoring<dim, device_t>(m_config_map);

      // all MPI procesus computes its local histogram
      const auto level_histo = monitor.compute_level_histogram(m_par_env, *m_mesh_map);
      const auto level_histo_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, level_histo);

      // convert histogram into a std::vector for ease using createAttribute right after
      std::size_t      nb_levels = static_cast<size_t>(level_max - level_min + 1);
      std::vector<int> level_histo_vector(nb_levels);
      for (size_t l = 0; l < nb_levels; ++l)
      {
        level_histo_vector[l] = level_histo_host[l];
      }

      group.createAttribute("level_histogram", level_histo_vector);
    }
  } // amr group

  // root group
  HighFive::Group root_group = m_hdf5_file->createGroup("/VTKHDF");
  root_group.createAttribute("Version", std::vector<int64_t>{ 2, 4 });
  root_group.createAttribute<std::string>("Type", "HyperTreeGrid");
  root_group.createAttribute<int64_t>("BranchFactor", 2);
  root_group.createAttribute<int64_t>("TransposedRootIndexing", 0);

  if constexpr (dim == 2)
  {
    root_group.createAttribute("Dimensions",
                               std::vector<int64_t>{ m_htg_skeleton.brick_sizes[IX] + 1,
                                                     m_htg_skeleton.brick_sizes[IY] + 1,
                                                     1 });

    std::vector<double> x_coords(static_cast<size_t>(m_htg_skeleton.brick_sizes[IX]) + 1);
    std::vector<double> y_coords(static_cast<size_t>(m_htg_skeleton.brick_sizes[IY]) + 1);
    std::vector<double> z_coords{ 0.0 };
    for (size_t i = 0; i <= static_cast<size_t>(m_htg_skeleton.brick_sizes[IX]); ++i)
      x_coords[i] = static_cast<double>(i);
    for (size_t j = 0; j <= static_cast<size_t>(m_htg_skeleton.brick_sizes[IY]); ++j)
      y_coords[j] = static_cast<double>(j);

#ifdef KALYPSSO_CORE_USE_MPI
    write_h5_parallel<double>(
      root_group, "XCoordinates", x_coords, xfer_props, m_par_env.mpi_comm());
    write_h5_parallel<double>(
      root_group, "YCoordinates", y_coords, xfer_props, m_par_env.mpi_comm());
    write_h5_parallel<double>(
      root_group, "ZCoordinates", z_coords, xfer_props, m_par_env.mpi_comm());
#else
    write_h5_serial<double>(root_group, "XCoordinates", x_coords);
    write_h5_serial<double>(root_group, "YCoordinates", y_coords);
    write_h5_serial<double>(root_group, "ZCoordinates", z_coords);
#endif // KALYPSSO_CORE_USE_MPI
  }
  else if constexpr (dim == 3)
  {
    root_group.createAttribute("Dimensions",
                               std::vector<int64_t>{ m_htg_skeleton.brick_sizes[IX] + 1,
                                                     m_htg_skeleton.brick_sizes[IY] + 1,
                                                     m_htg_skeleton.brick_sizes[IZ] + 1 });

    std::vector<double> x_coords(static_cast<size_t>(m_htg_skeleton.brick_sizes[IX]) + 1);
    std::vector<double> y_coords(static_cast<size_t>(m_htg_skeleton.brick_sizes[IY]) + 1);
    std::vector<double> z_coords(static_cast<size_t>(m_htg_skeleton.brick_sizes[IZ]) + 1);
    for (size_t i = 0; i <= static_cast<size_t>(m_htg_skeleton.brick_sizes[IX]); ++i)
      x_coords[i] = static_cast<double>(i);
    for (size_t j = 0; j <= static_cast<size_t>(m_htg_skeleton.brick_sizes[IY]); ++j)
      y_coords[j] = static_cast<double>(j);
    for (size_t k = 0; k <= static_cast<size_t>(m_htg_skeleton.brick_sizes[IZ]); ++k)
      z_coords[k] = static_cast<double>(k);

#ifdef KALYPSSO_CORE_USE_MPI
    write_h5_parallel<double>(
      root_group, "XCoordinates", x_coords, xfer_props, m_par_env.mpi_comm());
    write_h5_parallel<double>(
      root_group, "YCoordinates", y_coords, xfer_props, m_par_env.mpi_comm());
    write_h5_parallel<double>(
      root_group, "ZCoordinates", z_coords, xfer_props, m_par_env.mpi_comm());
#else
    write_h5_serial<double>(root_group, "XCoordinates", x_coords);
    write_h5_serial<double>(root_group, "YCoordinates", y_coords);
    write_h5_serial<double>(root_group, "ZCoordinates", z_coords);
#endif // KALYPSSO_CORE_USE_MPI
  }

  std::vector<int64_t> local_num_trees = { static_cast<int64_t>(m_htg_skeleton.tree_ids.size()) };
  std::vector<int64_t> local_num_depths = { static_cast<int64_t>(
    m_htg_skeleton.cells_per_depth.size()) };
  std::vector<int64_t> local_num_cells = { static_cast<int64_t>(m_htg_skeleton.total_htg_cells) };
  std::vector<int64_t> local_desc_size = { m_htg_skeleton.descriptors_num_bits };

#ifdef KALYPSSO_CORE_USE_MPI
  write_h5_parallel<int64_t>(
    root_group, "NumberOfTrees", local_num_trees, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<int64_t>(
    root_group, "NumberOfDepths", local_num_depths, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<int64_t>(
    root_group, "NumberOfCells", local_num_cells, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<int64_t>(
    root_group, "DescriptorsSize", local_desc_size, xfer_props, m_par_env.mpi_comm());

  write_h5_parallel<int64_t>(
    root_group, "TreeIds", m_htg_skeleton.tree_ids, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<int64_t>(
    root_group, "DepthPerTree", m_htg_skeleton.depth_per_tree, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<int64_t>(root_group,
                             "NumberOfCellsPerTreeDepth",
                             m_htg_skeleton.cells_per_depth,
                             xfer_props,
                             m_par_env.mpi_comm());
  write_h5_parallel<uint8_t>(
    root_group, "Descriptors", m_htg_skeleton.descriptors_packed, xfer_props, m_par_env.mpi_comm());
  write_h5_parallel<uint8_t>(
    root_group, "Mask", m_htg_skeleton.mask_packed, xfer_props, m_par_env.mpi_comm());
#else
  write_h5_serial<int64_t>(root_group, "NumberOfTrees", local_num_trees);
  write_h5_serial<int64_t>(root_group, "NumberOfDepths", local_num_depths);
  write_h5_serial<int64_t>(root_group, "NumberOfCells", local_num_cells);
  write_h5_serial<int64_t>(root_group, "DescriptorsSize", local_desc_size);

  write_h5_serial<int64_t>(root_group, "TreeIds", m_htg_skeleton.tree_ids);
  write_h5_serial<int64_t>(root_group, "DepthPerTree", m_htg_skeleton.depth_per_tree);
  write_h5_serial<int64_t>(root_group, "NumberOfCellsPerTreeDepth", m_htg_skeleton.cells_per_depth);
  write_h5_serial<uint8_t>(root_group, "Descriptors", m_htg_skeleton.descriptors_packed);
  write_h5_serial<uint8_t>(root_group, "Mask", m_htg_skeleton.mask_packed);
#endif // KALYPSSO_CORE_USE_MPI

  HighFive::Group cell_data_group = root_group.createGroup("CellData");

  if (m_config_map.getBool("output", "write_mesh_level", m_write_mesh_info))
  {
    auto amr_levels_bfs = HTGUtils<dim, device_t>::extract_leaf_levels_to_htg_bfs(
      m_htg_skeleton, *m_mesh_map, static_cast<size_t>(m_bx));
#ifdef KALYPSSO_CORE_USE_MPI
    write_h5_parallel<double>(
      cell_data_group, "level", amr_levels_bfs, xfer_props, m_par_env.mpi_comm());
#else
    write_h5_serial<double>(cell_data_group, "level", amr_levels_bfs);
#endif // KALYPSSO_CORE_USE_MPI
  }

} // HTGWriter<dim, device_t>::open

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
HTGWriter<dim, device_t>::close()
{

  // flush HDF5
  if (m_hdf5_file != nullptr)
  {
    m_hdf5_file->flush();
    delete m_hdf5_file;
    m_hdf5_file = nullptr;
  }

} // HTGWriter<dim, device_t>::close

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
HTGWriter<dim, device_t>::refresh_htg_skeleton(forest_t * forest)
{
  const auto brick_sizes = get_brick_sizes<dim>(m_config_map);

  m_htg_skeleton =
    std::move(HTGUtils<dim, device_t>::build_htg_skeleton(forest, brick_sizes, m_log2_bx));

} // HTGWriter<dim, device_t>::refresh_htg_skeleton()

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
HTGWriter<dim, device_t>::write_cell_data(DataArrayBlock<dim, real_t, device_t> const & data,
                                          int32_t                                       varIdx,
                                          const std::string                             varName)
{
  HighFive::Group cell_data_group = m_hdf5_file->getGroup("/VTKHDF/CellData");

  auto userdata_bfs =
    core::HTGUtils<dim, device_t>::extract_field_to_htg_bfs(m_htg_skeleton, data, varIdx);

#ifdef KALYPSSO_CORE_USE_MPI
  HighFive::DataTransferProps xfer_props;
  xfer_props.add(HighFive::UseCollectiveIO{});

  write_h5_parallel<double>(
    cell_data_group, varName, userdata_bfs, xfer_props, m_par_env.mpi_comm());
#else
  write_h5_serial<double>(cell_data_group, varName, userdata_bfs);
#endif // KALYPSSO_CORE_USE_MPI
}

// explicit template instantiation
template class HTGWriter<2, kalypsso::DefaultDevice>;
template class HTGWriter<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso
