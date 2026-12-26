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

#include <type_traits>


namespace kalypsso
{

namespace core
{

/**
 * A simple utility to check if an integer is power of 2
 */
template <typename T>
constexpr std::enable_if_t<std::is_integral_v<T>, bool>
is_power_of_two(T n) noexcept
{
  return (n > 0) && ((n & (n - 1)) == 0);
}

//! Compute log base 2 of an unsigned integer
template <typename T>
constexpr int
ilog2(T x)
{
  static_assert(std::is_unsigned_v<T>, "ilog2 requires an unsigned integer type");

  int res = 0;
  // Start checking from half the bit-width of type T
  for (int shift = sizeof(T) * 4; shift > 0; shift >>= 1)
  {
    if (x >= (T(1) << shift))
    {
      x >>= shift;
      res += shift;
    }
  }
  return res; // Returns 0 if x == 0
}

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
  using forest_t = typename p4est_t::forest_t;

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

  //! Recompute HTG skeleton from a new p4est
  void
  refresh_htg_skeleton(forest_t * forest);

  //! write cell data
  void
  write_cell_data(DataArrayBlock<dim, real_t, device_t> const & data,
                  int32_t                                       varIdx,
                  const std::string                             varName);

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

  //! log base 2 of m_bx
  int m_log2_bx;

  //! HyperTreeGrid skeleton
  HTGSkeleton<dim, device_t> m_htg_skeleton;

}; // class HTGWriter

// explicit template instantiation
extern template class HTGWriter<2, kalypsso::DefaultDevice>;
extern template class HTGWriter<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_HTGWRITER_H_
