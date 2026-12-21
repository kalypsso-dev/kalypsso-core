// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGUWriter.h
 */
#ifndef KALYPSSO_CORE_HTGWRITER_H_
#define KALYPSSO_CORE_HTGWRITER_H_

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost, DataArrayGhostedBlock<dim, device_t>
#include <kalypsso/core/HTGUtils.h>

#include <kalypsso/core/AMRMeshMonitoring.h> // for compute_level_histogram
#include <kalypsso/core/scan_utils.h>

#include <highfive/highfive.hpp>

namespace kalypsso
{

namespace core
{

// ================================================================================================
// ================================================================================================
/**
 * \brief HyperTreeGrid / VTKHDF writer.
 *
 * \tparam dim = 2 or 3
 */
template <size_t dim, typename device_t>
class HTGWriter
{

public:
  using DataArrayBlockHost_t = DataArrayBlock<dim, real_t, HostDevice>;

  using p4est_t = typename p4est::Wrapper<dim>;

  using MeshMap_t = MeshMap<dim, device_t>;
  using orchard_key_view_t = typename orchard_key_base_t<device_t>::view_t;
  using orchard_key_view_host_t = typename orchard_key_base_t<device_t>::view_host_t;

  /**
   * \brief Constructor.
   *
   * \param[in] par_env is the parallel environment (to access MPI_Comm)
   * \param[in] config_map to access parameters settings
   * \param[in] mesh_map to get access to orchard keys (as kokkos view) and amr_mesh_info
   * \param[in] xdmf_main_suffix is a string used to create filename for main xdmf file
   */
  HTGWriter(ParallelEnv const &        par_env,
            ConfigMap const &          config_map,
            std::shared_ptr<MeshMap_t> mesh_map);

  //! destructor
  virtual ~HTGWriter();

  /**
   * To be called as often as the mesh changes (refine/coarsen/balance/repartition).
   *
   * Recompute local (current MPI proc) and global (all MPI proc) number
   * of quadrants (forest leaves) and mesh block nodes.
   */
  void
  update_mesh_info();

  /**
   * \brief Open the HDF5 and XMF files for writing.
   *
   * Also includes this file inside the main xmf file, if needed.
   */
  void
  open(std::string basename, std::string outDir);

  /**
   * \brief Close the HDF5 and XMF files.
   *
   * Also closes the main xmf file, if it was opened.
   */
  void
  close();

  ParallelEnv const & m_par_env;
  ConfigMap const &   m_config_map;

  std::shared_ptr<MeshMap_t> m_mesh_map;
  std::string                m_basename;        //!< the base name of the two files
  bool                       m_write_mesh_info; //!< write mesh info (oct level, mpi proc, ...)
  bool                       m_write_tree;      //!< default write_mesh_info (false)
  bool                       m_write_level;     //!< default write_mesh_info (false)
  bool                       m_write_rank;      //!< default write_mesh_info (false)
  bool                       m_write_iOct;      //!< default false
  HighFive::File *           m_hdf5_file;       //!< HDF5 file descriptor

  int m_bx; //!< block size along x
  int m_by; //!< block size along y
  int m_bz; //!< block size along z

}; // class HTGWriter

// explicit template instantiation
extern template class HTGWriter<2, kalypsso::DefaultDevice>;
extern template class HTGWriter<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_HTGWRITER_H_
