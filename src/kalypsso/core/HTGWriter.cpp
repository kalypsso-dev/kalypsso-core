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
  , m_hdf5_file()
  , m_bx(config_map.getInteger("amr", "bx", 1))
  , m_by(config_map.getInteger("amr", "by", 1))
  , m_bz(config_map.getInteger("amr", "bz", 1))
{}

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

} // namespace core

} // namespace kalypsso
