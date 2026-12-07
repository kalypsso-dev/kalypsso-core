// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MeshGhostsExchangerMaskedData.cpp
 */

#include <kalypsso/core/MeshGhostsExchangerMaskedData.h>

#include <kalypsso/core/DataArrayUtils.h>

namespace kalypsso
{
// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::resize(size_t num_var_per_cell, size_t mask_id)
{
  // const auto current_capacity = m_storage.size();
  // const auto num_blocks = static_cast<size_t>(m_amr_mesh.local_num_mirrors()) +
  //                         static_cast<size_t>(m_amr_mesh.local_num_ghosts());
  // const auto requested_capacity = data_size_per_quad * num_blocks;

  // if (requested_capacity > current_capacity)
  // {
  //   // enlarge capacity by factor capacity_growth_rate
  //   size_t new_storage_capacity =
  //     DataArrayUtils::allocated_capacity(static_cast<size_t>(requested_capacity));

  //   Kokkos::resize(
  //     Kokkos::view_alloc(Kokkos::WithoutInitializing), m_storage, new_storage_capacity);
  // }

  // const auto offset = data_size_per_quad * static_cast<size_t>(m_amr_mesh.local_num_mirrors());
  // // clang-format off
  // m_send =
  //   comm_buffer_unmanaged_t(m_storage.data(),
  //                           data_size_per_quad *
  //                           static_cast<size_t>(m_amr_mesh.local_num_mirrors()));
  // m_recv =
  //   comm_buffer_unmanaged_t(m_storage.data() + offset,
  //                           data_size_per_quad *
  //                           static_cast<size_t>(m_amr_mesh.local_num_ghosts()));
  // // clang-format on

  // // This is essentially what the value is
  // m_data_size_per_quad = data_size_per_quad;

} // resize

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
auto
MeshGhostsExchangerMaskedData<dim, T, device_t>::allocated_size_in_bytes() const -> size_t
{
  return m_storage.size() * sizeof(T);
}

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::pack_mirror_data(DataArrayBlock_t userdata_block)
{

  // auto amr_hashmap = m_mesh_map.hashmap();
  // auto num_mirror_quad = m_amr_mesh.local_num_mirrors();

  // // number of cells per block, and scalar values per cell
  // const auto num_cells = userdata_block.num_cells();
  // const auto bSizes = userdata_block.block_size();
  // const auto num_vars = userdata_block.num_vars();

  // [[maybe_unused]] auto local_num_quadrants = m_amr_mesh.local_num_quadrants();

  // // make sure m_send buffer was allocated with the right size
  // assertm(static_cast<size_t>(num_cells) * static_cast<size_t>(num_vars) *
  //             static_cast<size_t>(num_mirror_quad) ==
  //           m_send.extent(0),
  //         "[MeshGhostsExchangerMaskedData::pack_mirror_data] send buffer has wrong size");

  // auto mir_data = DataArrayBlockUnmanaged_t(m_send.data(), bSizes, num_vars, num_mirror_quad);

  // {
  //   // traverse the list of mirror keys, and for each key try to find it in the hashmap
  //   Kokkos::parallel_for(
  //     "pack_mirror_data - block - cell center data",
  //     Kokkos::RangePolicy<exec_space>(0, num_mirror_quad * num_cells),
  //     KOKKOS_LAMBDA(const int64_t & global_index) {
  //       const auto imirror = global_index / num_cells;
  //       const auto icell = global_index - imirror * num_cells;
  //       auto       key = mirror_keys_device(imirror);

  //       // find key index in map
  //       auto key_index_map = amr_hashmap.find(key);

  //       // first check if key exists in the hashmap, if it exists, it means we found a matching
  //       // owned mirror quadrant
  //       if (amr_hashmap.valid_at(key_index_map))
  //       {
  //         auto userdata_index = amr_hashmap.value_at(key_index_map);
  //         KOKKOS_ASSERT(
  //           userdata_index < local_num_quadrants &&
  //           "[MeshGhostsExchangerMaskedData::pack_mirror_data] index must correspond to a locally
  //           " "owned quadrant.");
  //         for (int32_t ivar = 0; ivar < num_vars; ++ivar)
  //         {
  //           mir_data(icell, ivar, imirror) = userdata_block(icell, ivar, userdata_index);
  //         }
  //       }
  //     });
  // }
  // Kokkos::fence();

} // pack_mirror_data - block (cell-center) version

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::unpack_ghost_data(DataArrayBlock_t userdata_block)
{
  // // get the number of owned quadrants in local MPI process
  // const auto num_owned_quad = m_amr_mesh.local_num_quadrants();

  // // get the number of ghost quadrants in local MPI process
  // const auto num_ghost_quad = m_amr_mesh.local_num_ghosts();

  // // number of cells per block, and scalar values per cell
  // const auto num_cells = userdata_block.num_cells();
  // const auto bSizes = userdata_block.block_size();
  // const auto num_vars = userdata_block.num_vars();
  // const auto num_elts_per_quad = num_cells * num_vars;

  // // make sure m_recv buffer was allocated with the right size
  // assertm(static_cast<size_t>(num_ghost_quad) * static_cast<size_t>(num_vars) *
  //             static_cast<size_t>(num_cells) ==
  //           m_recv.extent(0),
  //         "[MeshGhostsExchangerMaskedData::pack_mirror_data] receive buffer has wrong size");

  // auto recv_data = DataArrayBlockUnmanaged_t(m_recv.data(), bSizes, num_vars, num_ghost_quad);

  // auto recv_range = std::pair<std::size_t, std::size_t>(
  //   num_elts_per_quad * num_owned_quad, num_elts_per_quad * (num_owned_quad + num_ghost_quad));
  // auto userdata_block_ghost = Kokkos::subview(userdata_block.logical_view(), recv_range);

  // Kokkos::deep_copy(userdata_block_ghost, recv_data.logical_view());

  // Kokkos::fence();

} // unpack_ghost_data - cell-center block version

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::do_mpi_send_recv()
{
  // total number of MPI procs
  auto num_procs = m_par_env.size();

  // vector of MPI request for asynchronous send and receives
  std::vector<MPI_Request> requests;

  uint32_t num_requests_recv = 0;
  uint32_t num_requests_send = 0;

  // the following could be factorized in AMRmesh class (where the ghost object is stored)
  //
  // Compute the total number of MPI request (send and receive)
  //
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    auto nghosts = m_amr_mesh.local_num_ghosts(iproc);
    KALYPSSO_ASSERT(nghosts >= 0);
    if (nghosts > 0)
    {
      num_requests_recv++;
    }

    auto nmirrors = m_amr_mesh.local_num_mirrors(iproc);
    KALYPSSO_ASSERT(nmirrors >= 0);
    if (nmirrors > 0)
    {
      num_requests_send++;
    }
  }
  requests.resize(num_requests_recv + num_requests_send);

  //
  // Start to receive ghost data. num_recv is the total number of message to receive.
  //
  uint32_t num_recv = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    // number of ghosts quadrants owned by remote MPI process iproc
    auto nghosts = m_amr_mesh.local_num_ghosts(iproc);
    KALYPSSO_ASSERT(nghosts >= 0);

    // if nghosts = 0, it means MPI process don't actually own ghosts, we won't receive any data
    // from MPI process iproc

    // remote MPI process iproc actually owns interesting data, we want to receive those data
    if (nghosts > 0)
    {
      // auto recv_range = std::pair<std::size_t, std::size_t>(
      //   static_cast<size_t>(m_amr_mesh.ghost()->proc_offsets[iproc]) * m_data_size_per_quad,
      //   static_cast<size_t>((m_amr_mesh.ghost()->proc_offsets[iproc] + nghosts)) *
      //     m_data_size_per_quad);
      // auto recv_buff = Kokkos::subview(m_recv, recv_range);

      // requests[num_recv] =
      //   m_par_env.comm().MPI_Irecv(recv_buff, iproc, KALYPSSO_COMM_GHOST_EXCHANGE_TAG);

      num_recv++;
    }
  } // end for iproc

  //
  // Start to send mirror data. num_send is the total number of message to send.
  //
  uint32_t num_send = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    // number of mirror quadrants owned by current MPI process to be filled
    auto nmirrors = m_amr_mesh.local_num_mirrors(iproc);
    KALYPSSO_ASSERT(nmirrors >= 0);

    // if nmirrors = 0, it means current MPI process don't need to send data to MPI process
    // iproc

    if (nmirrors > 0)
    {
      // auto send_range = std::pair<std::size_t, std::size_t>(
      //   static_cast<size_t>(m_amr_mesh.ghost()->mirror_proc_offsets[iproc]) *
      //   m_data_size_per_quad, static_cast<size_t>((m_amr_mesh.ghost()->mirror_proc_offsets[iproc]
      //   + nmirrors)) *
      //     m_data_size_per_quad);
      // auto send_buff = Kokkos::subview(m_send, send_range);

      // requests[num_requests_recv + num_send] =
      //   m_par_env.comm().MPI_Isend(send_buff, iproc, KALYPSSO_COMM_GHOST_EXCHANGE_TAG);

      num_send++;
    }
  } // end for iproc

  //
  // let's wait for all send/recv comm to finish
  //
  m_par_env.comm().MPI_Waitall(num_requests_recv + num_requests_send, requests.data());

} // do_mpi_send_recv

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::exchange(DataArrayBlock_t userdata_block,
                                                          size_t           mask_id)
{

  // check if (re-)allocation needed
  resize(userdata_block.num_vars(), mask_id);

  pack_mirror_data(userdata_block);

  do_mpi_send_recv();

  unpack_ghost_data(userdata_block);

} // exchange

// explicit template instantiation
template class MeshGhostsExchangerMaskedData<2, real_t, DefaultDevice>;
template class MeshGhostsExchangerMaskedData<3, real_t, DefaultDevice>;

} // namespace kalypsso
