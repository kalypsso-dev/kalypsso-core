// SPDX-FileCopyrightText: 2025 kalypsso authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file AMRManager.cpp
 *
 * \brief Contains the definition of AMRManager.
 */

#include <kalypsso/core/AMRManager.h>
#include <kalypsso/core/amr_cycle_profiling.h>

#include <kalypsso/core/UserDataRemapper.h>
#include <kalypsso/core/ComputeRefineFlags.h>
#include <kalypsso/core/config_utils.h>
#include <kalypsso/core/brick_utils.h>

namespace kalypsso
{

namespace core
{

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
AMRManager<dim, device_t>::AMRManager(ParallelEnv const & par_env, ConfigMap const & config_map)
  : m_par_env(par_env)
  , m_config_map(config_map)
  , m_mesh(par_env, config_map)
  , m_mesh_map(std::make_shared<MeshMap<dim, device_t>>(config_map, par_env))
  , m_octant_connectivity(par_env,
                          get_brick_sizes<dim>(config_map),
                          get_brick_periodicity<dim>(config_map))
  , m_amr_context(0)
#ifdef KALYPSSO_CORE_USE_MPI
  , m_mirror_connectivity(par_env,
                          get_brick_sizes<dim>(config_map),
                          get_brick_periodicity<dim>(config_map))
  , m_mirror_metadata(par_env)
  , m_mirror_and_ghost_bit_mask_array(par_env, config_map)
  , m_mesh_ghosts_exchanger(config_map, par_env, m_mesh, *m_mesh_map)
  , m_mesh_ghosts_exchanger_masked_data(par_env,
                                        m_mesh,
                                        m_mirror_and_ghost_bit_mask_array,
                                        m_mirror_metadata)
  , m_mesh_partitioner(config_map, par_env)
#endif // KALYPSSO_CORE_USE_MPI
  , m_htg_writer(par_env, config_map, m_mesh_map)
  , m_profiling_mgr(par_env)
{
  rebuild(true);
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::reset_amr_flags()
{
  m_amr_context.resize_amrflags(get_nb_owned());
  m_amr_context.reset_amrflags();
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::rebuild_from_context()
{
  const auto changed = m_amr_context.adapt_mesh(m_mesh.forest());
  rebuild(changed);
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::rebuild(bool reset_ghosts)
{
  KALYPSSO_PROFILING_REGION_HOST(m_profiling_mgr, AMR_CYCLE_REBUILD);

  if (reset_ghosts)
  {
    m_mesh.reset_ghost();
  }
  m_mesh_map->compute_outside_quad_info(m_mesh.forest(), m_mesh.ghost());
  m_mesh_map->update_hashmap(m_mesh.forest(), m_mesh.ghost(), true);
  m_mesh_map->update_mirror_orchard_keys(m_mesh.ghost());
  m_mesh_map->update_amr_mesh_info(m_mesh.forest(), m_mesh.ghost());
  m_mesh_map->update_orchard_keys(m_mesh.forest(), m_mesh.ghost());
  m_mesh_map->update_conformal_status();

  // refresh octant to octant connectivity
  constexpr bool mirror_octants_only = false;
  NeighborConnectivity<dim, device_t>::refresh(
    m_mirror_connectivity, *m_mesh_map, mirror_octants_only);

#ifdef KALYPSSO_CORE_USE_MPI
  refresh_mirror_and_ghost_metadata();
#endif // KALYPSSO_CORE_USE_MPI

  // if (m_par_env.rank() == 0)
  // {
  //   const auto num_mask = dim == 2 ? 3 : 4;
  //   for (size_t i_mask = 0; i_mask < num_mask; ++i_mask)
  //   {
  //     m_mirror_and_ghost_bit_mask_array.mask_config(i_mask).print();
  //   }
  // }

  if (m_config_map.getBool("output", "htg_enabled", false))
  {
    m_htg_writer.refresh_htg_skeleton(m_mesh.forest());
  }
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::repartition_mesh()
{
#ifdef KALYPSSO_CORE_USE_MPI
  m_mesh_partitioner.partition_mesh(m_mesh.forest());
#endif // KALYPSSO_CORE_USE_MPI
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::repartition_userdata(
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data,
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data_aux)
{
#ifdef KALYPSSO_CORE_USE_MPI
  m_mesh_partitioner.repartition_userdata(solver_data, solver_data_aux);
#endif // KALYPSSO_CORE_USE_MPI
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::repartition_userdata(
  [[maybe_unused]] FaceDataArrayBlock<dim, real_t, device_t> & solver_data,
  [[maybe_unused]] FaceDataArrayBlock<dim, real_t, device_t> & solver_data_aux)
{
#ifdef KALYPSSO_CORE_USE_MPI
  m_mesh_partitioner.repartition_userdata(solver_data, solver_data_aux);
#endif // KALYPSSO_CORE_USE_MPI
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::load_balancing(
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data,
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data_aux)
{
#ifdef KALYPSSO_CORE_USE_MPI
  KALYPSSO_PROFILING_REGION_HOST(m_profiling_mgr, AMR_CYCLE_LOAD_BALANCING);
  repartition_mesh();
  repartition_userdata(solver_data, solver_data_aux);
  rebuild(true);
  solver_data_aux.resize(get_nb_total());
  my_swap(solver_data, solver_data_aux);
#endif // KALYPSSO_CORE_USE_MPI
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::load_balancing_and_copy(
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data,
  [[maybe_unused]] DataArrayBlock<dim, real_t, device_t> & solver_data_aux)
{
#ifdef KALYPSSO_CORE_USE_MPI
  KALYPSSO_PROFILING_REGION_HOST(m_profiling_mgr, AMR_CYCLE_LOAD_BALANCING);
  load_balancing(solver_data, solver_data_aux);
  Kokkos::deep_copy(solver_data_aux.logical_view(), solver_data.logical_view());
#endif // KALYPSSO_CORE_USE_MPI
}

#ifdef KALYPSSO_CORE_USE_MPI
// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
void
AMRManager<dim, device_t>::refresh_mirror_and_ghost_metadata()
{
  KALYPSSO_PROFILING_REGION_HOST(m_profiling_mgr, AMR_CYCLE_REFRESH_MIRROR_AND_GHOST);

  // update/refresh mirror quadrant neighborhood connectivity
  constexpr bool mirror_octants_only = true;
  NeighborConnectivity<dim, device_t>::refresh(
    m_mirror_connectivity, *m_mesh_map, mirror_octants_only);

  // update mirror metadata
  m_mirror_metadata.update(*m_mesh_map, m_mesh, m_mirror_connectivity, m_config_map);

  m_mirror_and_ghost_bit_mask_array.update_all_masks(
    *m_mesh_map, m_mesh, m_mirror_metadata, m_mirror_connectivity);
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
auto
AMRManager<dim, device_t>::register_mirror_bit_mask(
  block_size_t<dim> const &      block_sizes,
  shift_t<dim> const &           shift,
  block_size_t<dim> const &      cell_ghost_sizes,
  MirrorAndGhostBitMaskArrayType mirror_bit_mask_type) -> size_t
{
  return m_mirror_and_ghost_bit_mask_array.register_mirror_bit_mask(
    block_sizes, shift, cell_ghost_sizes, mirror_bit_mask_type);
}

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
auto
AMRManager<dim, device_t>::register_mirror_bit_mask(
  block_size_t<dim> const &              block_sizes,
  MirrorAndGhostBitMaskArrayType const & mirror_bit_mask_type) -> size_t
{
  return m_mirror_and_ghost_bit_mask_array.register_mirror_bit_mask(block_sizes,
                                                                    mirror_bit_mask_type);
}
#endif // KALYPSSO_CORE_USE_MPI

// ================================================================================================
// ================================================================================================
template <size_t dim, typename device_t>
auto
AMRManager<dim, device_t>::allocated_size_in_bytes() const -> uint64_t
{
  uint64_t size = 0;

#ifdef KALYPSSO_CORE_USE_MPI
  size += m_mirror_connectivity.allocated_size_in_bytes();
  size += m_mirror_metadata.allocated_size_in_bytes();
  size += m_mirror_and_ghost_bit_mask_array.allocated_size_in_bytes();
  size += m_mesh_ghosts_exchanger.allocated_size_in_bytes();
  size += m_mesh_ghosts_exchanger_masked_data.allocated_size_in_bytes();
#endif // KALYPSSO_CORE_USE_MPI

  return size;
}

// ================================================================================================
// ================================================================================================
template class AMRManager<2, kalypsso::DefaultDevice>;
template class AMRManager<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso
