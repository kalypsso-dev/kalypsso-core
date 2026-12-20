// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGWriter.cpp
 */
#include <kalypsso/core/HTGWriter.h>

namespace kalypsso
{

namespace core
{

// ====================================================================
// ====================================================================
std::vector<uint8_t>
pack_bits_msb(const std::vector<uint8_t> & bits)
{
  size_t               num_bytes = (bits.size() + 7) / 8;
  std::vector<uint8_t> packed(num_bytes, 0);
  for (size_t i = 0; i < bits.size(); ++i)
  {
    if (bits[i] != 0)
    {
      packed[i / 8] |= static_cast<uint8_t>(1 << (7 - (i % 8)));
    }
  }
  return packed;
}


// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
HTGSkeleton<dim, device_t>
HTGUtils<dim, device_t>::build_htg_skeleton(HTGUtils<dim, device_t>::forest_t * forest,
                                            brick_size_t<dim> const &           brick_sizes,
                                            int                                 log2_block_size)
{
  constexpr auto NB_CHILDREN = p4est::Wrapper<dim>::NB_CHILDREN;

  HTGSkeleton<dim, device_t> skel;
  skel.brick_sizes = brick_sizes;
  skel.log2_block_size = log2_block_size;
  skel.total_local_leaves = static_cast<size_t>(forest->local_num_quadrants);

  constexpr size_t    UNSET_OFFSET = std::numeric_limits<size_t>::max();
  std::vector<size_t> host_leaf_offsets(skel.total_local_leaves, UNSET_OFFSET);

  std::vector<uint8_t> local_bits_unpacked;
  std::vector<uint8_t> local_mask_unpacked;

  size_t current_cell_offset = 0;
  size_t leaf_global_counter = 0;

  for (p4est::topidx_t t = forest->first_local_tree; t <= forest->last_local_tree; ++t)
  {
    tree_t *     tree = p4est::Wrapper<dim>::tree_array_index(forest->trees, t);
    const size_t num_leaves = tree->quadrants.elem_count;
    if (num_leaves == 0)
      continue;

    const int forest_max_level = tree->maxlevel;
    const int htg_max_level = forest_max_level + log2_block_size;

    p4est::topidx_t v0 = forest->connectivity->tree_to_vertex[NB_CHILDREN * t + 0];
    int             ix = static_cast<int>(std::llround(forest->connectivity->vertices[3 * v0 + 0]));
    int             iy = static_cast<int>(std::llround(forest->connectivity->vertices[3 * v0 + 1]));
    int             iz = static_cast<int>(std::llround(forest->connectivity->vertices[3 * v0 + 2]));
    if constexpr (dim == 2)
    {
      skel.tree_ids.push_back(static_cast<int64_t>(ix + brick_sizes[IX] * iy));
    }
    else if constexpr (dim == 3)
    {
      skel.tree_ids.push_back(
        static_cast<int64_t>(ix + brick_sizes[IX] * (iy + brick_sizes[IY] * iz)));
    }
    skel.depth_per_tree.push_back(htg_max_level + 1);

    using CoordKey2D = std::tuple<p4est::qcoord_t, p4est::qcoord_t>;
    using CoordKey3D = std::tuple<p4est::qcoord_t, p4est::qcoord_t, p4est::qcoord_t>;
    using CoordKey_t = std::conditional_t<dim == 2, CoordKey2D, CoordKey3D>;

    std::vector<std::vector<CoordKey_t>> active_nodes(forest_max_level + 1);
    std::vector<std::vector<bool>>       is_internal(forest_max_level + 1);
    std::vector<std::vector<size_t>>     global_leaf_at_node(forest_max_level + 1);

    std::vector<CoordKey_t> last_ancestor(forest_max_level + 1);
    std::vector<bool>       has_last(forest_max_level + 1, false);

    for (size_t i = 0; i < num_leaves; ++i)
    {
      const quadrant_t * q = p4est::Wrapper<dim>::quadrant_array_index(&tree->quadrants, i);
      const int          q_level = q->level;

      for (int l = 0; l <= q_level; ++l)
      {
        const int shift = p4est::Wrapper<dim>::MAXLEVEL - l;

        auto anc = [&]() {
          if constexpr (dim == 2)
          {
            return CoordKey2D{ q->x >> shift, q->y >> shift };
          }
          else if constexpr (dim == 3)
          {
            return CoordKey3D{ q->x >> shift, q->y >> shift, q->z >> shift };
          }
        }();

        if (!has_last[l] || anc != last_ancestor[l])
        {
          last_ancestor[l] = anc;
          has_last[l] = true;
          active_nodes[l].push_back(anc);
          is_internal[l].push_back(l < q_level);
          global_leaf_at_node[l].push_back(leaf_global_counter + i);
        }
      }
    }
    leaf_global_counter += num_leaves;

    std::vector<SubdividedNode<dim>> current_parents;
    std::vector<size_t>              child_cursors(forest_max_level + 1, 0);

    // process level 0 : tree t root
    skel.cells_per_depth.push_back(1);
    local_mask_unpacked.push_back(0);

    if (is_internal[0][0])
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(1);
      current_cell_offset += 1;
      current_parents.push_back({ false, 0, 0, 0, 0, 0 });
    }
    else if (log2_block_size > 0)
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(1);
      current_cell_offset += 1;
      current_parents.push_back({ true, 0, 0, 0, global_leaf_at_node[0][0], 1 });
    }
    else
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(0);
      host_leaf_offsets[global_leaf_at_node[0][0]] = current_cell_offset;
      current_cell_offset += 1;
    }

    // process level l in (1 .. htg_max_level)
    for (int l = 1; l <= htg_max_level; ++l)
    {
      std::vector<SubdividedNode<dim>> next_parents;
      int64_t                          count_at_level = 0;

      for (const auto & parent : current_parents)
      {
        if (!parent.is_block_internal)
        {
          const auto dz_max = dim == 2 ? 1 : 2;

          for (int dz = 0; dz < dz_max; ++dz)
          {
            for (int dy = 0; dy < 2; ++dy)
            {
              for (int dx = 0; dx < 2; ++dx)
              {
                auto expected_child = [&]() {
                  if constexpr (dim == 2)
                  {
                    return CoordKey2D{ (parent.px << 1) + dx, (parent.py << 1) + dy };
                  }
                  else if constexpr (dim == 3)
                  {
                    return CoordKey3D{ (parent.px << 1) + dx,
                                       (parent.py << 1) + dy,
                                       (parent.pz << 1) + dz };
                  }
                }();

                count_at_level++;

                size_t & cursor = child_cursors[l];
                if (cursor < active_nodes[l].size() && active_nodes[l][cursor] == expected_child)
                {
                  bool   child_is_forest_internal = is_internal[l][cursor];
                  size_t g_leaf_idx = global_leaf_at_node[l][cursor];
                  cursor++;

                  local_mask_unpacked.push_back(0);

                  if (child_is_forest_internal)
                  {
                    if (l < htg_max_level)
                      local_bits_unpacked.push_back(1);
                    current_cell_offset += 1;
                    if constexpr (dim == 2)
                    {
                      next_parents.push_back(
                        { false,
                          { std::get<0>(expected_child), std::get<1>(expected_child) },
                          0,
                          0 });
                    }
                    else if constexpr (dim == 3)
                    {
                      next_parents.push_back({ false,
                                               { std::get<0>(expected_child),
                                                 std::get<1>(expected_child),
                                                 std::get<2>(expected_child) },
                                               0,
                                               0 });
                    }
                  }
                  else if (log2_block_size > 0)
                  {
                    if (l < htg_max_level)
                      local_bits_unpacked.push_back(1);
                    current_cell_offset += 1;
                    if constexpr (dim == 2)
                    {
                      next_parents.push_back({ true, { 0, 0 }, g_leaf_idx, 1 });
                    }
                    else if constexpr (dim == 3)
                    {
                      next_parents.push_back({ true, { 0, 0, 0 }, g_leaf_idx, 1 });
                    }
                  }
                  else
                  {
                    if (l < htg_max_level)
                      local_bits_unpacked.push_back(0);
                    host_leaf_offsets[g_leaf_idx] = current_cell_offset;
                    current_cell_offset += 1;
                  }
                }
                else
                {
                  if (l < htg_max_level)
                    local_bits_unpacked.push_back(0);
                  local_mask_unpacked.push_back(1);
                  current_cell_offset += 1;
                }
              } // for dx
            } // for dy
          } // for dz
        }
        else
        {
          if (parent.sub_level < log2_block_size)
          {
            for (int c = 0; c < NB_CHILDREN; ++c)
            {
              count_at_level++;
              local_mask_unpacked.push_back(0);
              if (l < htg_max_level)
                local_bits_unpacked.push_back(1);
              current_cell_offset += 1;
              if constexpr (dim == 2)
              {
                next_parents.push_back(
                  { true, { 0, 0 }, parent.global_leaf_idx, parent.sub_level + 1 });
              }
              else if constexpr (dim == 3)
              {
                next_parents.push_back(
                  { true, { 0, 0, 0 }, parent.global_leaf_idx, parent.sub_level + 1 });
              }
            }
          }
          else
          {
            for (int c = 0; c < NB_CHILDREN; ++c)
            {
              count_at_level++;
              local_mask_unpacked.push_back(0);
              if (l < htg_max_level)
                local_bits_unpacked.push_back(0);
            }
            if (host_leaf_offsets[parent.global_leaf_idx] == UNSET_OFFSET)
            {
              host_leaf_offsets[parent.global_leaf_idx] = current_cell_offset;
            }
            current_cell_offset += 8;
          }
        }
      }

      skel.cells_per_depth.push_back(count_at_level);
      current_parents = std::move(next_parents);
    }
  }

  skel.total_htg_cells = current_cell_offset;
  skel.descriptors_num_bits = static_cast<int64_t>(local_bits_unpacked.size());
  skel.descriptors_packed = pack_bits_msb(local_bits_unpacked);
  skel.mask_packed = pack_bits_msb(local_mask_unpacked);

  // Copy offsets table to device memory
  skel.device_leaf_offsets =
    Kokkos::View<size_t *, device_t>("htg_device_leaf_offsets", skel.total_local_leaves);
  if (skel.total_local_leaves > 0)
  {
    auto host_view = Kokkos::View<const size_t *, Kokkos::HostSpace>(host_leaf_offsets.data(),
                                                                     skel.total_local_leaves);
    Kokkos::deep_copy(skel.device_leaf_offsets, host_view);
  }

  return skel;

} // HTGUtils<dim, device_t>::build_htg_skeleton

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
std::vector<double>
HTGUtils<dim, device_t>::extract_field_to_htg_bfs(
  HTGSkeleton<dim, device_t> const &            skel,
  DataArrayBlock<dim, real_t, device_t> const & data,
  int                                           i_var)
{
  {
    const auto shape = data.shape();
    assertm((shape[IX] == shape[IY]), "Block sizes must be the same in all directions");
    if constexpr (dim == 3)
    {
      assertm((shape[IX] == shape[IZ]), "Block sizes must be the same in all directions");
    }
  }

  const int log2_block_size = skel.log2_block_size;
  const int N = 1 << log2_block_size;

  Kokkos::View<double *, device_t> device_cell_data("htg_device_cell_data", skel.total_htg_cells);
  Kokkos::deep_copy(device_cell_data, 0.0);

  if (skel.total_local_leaves > 0)
  {
    const auto leaf_offsets = skel.device_leaf_offsets;

    const size_t total_num_cells = skel.total_local_leaves * data.num_cells();
    Kokkos::RangePolicy<typename device_t::execution_space> policy(0, total_num_cells);

    Kokkos::parallel_for(
      "extract_field", policy, KOKKOS_LAMBDA(const size_t index) {
        // index = ix + N * iy + N*N
        const size_t i_oct = index / data.num_cells();
        const size_t i_cell = index - i_oct * data.num_cells();
        const auto   ijk = icell_to_icoord<dim>(i_cell, data.shape());

        double val = static_cast<double>(data(i_cell, i_var, i_oct));

        uint32_t morton_idx = (log2_block_size > 0) ? morton_encode(ijk, log2_block_size) : 0;
        device_cell_data(leaf_offsets(i_oct) + morton_idx) = val;
      });
    Kokkos::fence();
  }

  std::vector<double> host_cell_data_bfs(skel.total_htg_cells, 0.0);
  if (skel.total_htg_cells > 0)
  {
    auto host_unmanaged =
      Kokkos::View<double *, Kokkos::HostSpace>(host_cell_data_bfs.data(), skel.total_htg_cells);
    Kokkos::deep_copy(host_unmanaged, device_cell_data);
  }

  return host_cell_data_bfs;

} // HTGUtils<dim, device_t>::extract_field_to_htg_bfs

#ifdef KALYPSSO_CORE_USE_HDF5
// =========================================================================================
// =========================================================================================
void
write_h5_parallel_raw(hid_t        loc_id,
                      const char * name,
                      hid_t        h5_type,
                      const void * data_ptr,
                      hsize_t      local_count,
                      hid_t        xfer_plist,
                      MPI_Comm     comm)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  hsize_t global_count = 0, offset = 0;
  MPI_Allreduce(&local_count, &global_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
  MPI_Exscan(&local_count, &offset, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
  if (rank == 0)
    offset = 0;

  hid_t filespace = H5Screate_simple(1, &global_count, nullptr);
  hid_t dset_id =
    H5Dcreate2(loc_id, name, h5_type, filespace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

  if (local_count > 0)
  {
    H5Sselect_hyperslab(filespace, H5S_SELECT_SET, &offset, nullptr, &local_count, nullptr);
    hid_t memspace = H5Screate_simple(1, &local_count, nullptr);
    H5Dwrite(dset_id, h5_type, memspace, filespace, xfer_plist, data_ptr);
    H5Sclose(memspace);
  }
  else
  {
    H5Sselect_none(filespace);
    hsize_t zero = 0;
    hid_t   memspace = H5Screate_simple(1, &zero, nullptr);
    H5Sselect_none(memspace);
    H5Dwrite(dset_id, h5_type, memspace, filespace, xfer_plist, nullptr);
    H5Sclose(memspace);
  }

  H5Dclose(dset_id);
  H5Sclose(filespace);
}

// =========================================================================================
// =========================================================================================
void
write_h5_parallel_int64(hid_t                        loc_id,
                        const char *                 name,
                        const std::vector<int64_t> & data,
                        hid_t                        xfer,
                        MPI_Comm                     comm)
{
  write_h5_parallel_raw(
    loc_id, name, H5T_NATIVE_INT64, data.data(), static_cast<hsize_t>(data.size()), xfer, comm);
}

// =========================================================================================
// =========================================================================================
void
write_h5_parallel_uint8(hid_t                        loc_id,
                        const char *                 name,
                        const std::vector<uint8_t> & data,
                        hid_t                        xfer,
                        MPI_Comm                     comm)
{
  write_h5_parallel_raw(
    loc_id, name, H5T_NATIVE_UINT8, data.data(), static_cast<hsize_t>(data.size()), xfer, comm);
}

// =========================================================================================
// =========================================================================================
void
write_h5_parallel_double(hid_t                       loc_id,
                         const char *                name,
                         const std::vector<double> & data,
                         hid_t                       xfer,
                         MPI_Comm                    comm)
{
  write_h5_parallel_raw(
    loc_id, name, H5T_NATIVE_DOUBLE, data.data(), static_cast<hsize_t>(data.size()), xfer, comm);
}

// =========================================================================================
// =========================================================================================
void
write_h5_attr_int64_array(hid_t obj_id, const char * name, const std::vector<int64_t> & vals)
{
  hsize_t dims[1] = { static_cast<hsize_t>(vals.size()) };
  hid_t   space_id = H5Screate_simple(1, dims, nullptr);
  hid_t   attr_id = H5Acreate2(obj_id, name, H5T_NATIVE_INT64, space_id, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr_id, H5T_NATIVE_INT64, vals.data());
  H5Aclose(attr_id);
  H5Sclose(space_id);
}

// =========================================================================================
// =========================================================================================
void
write_h5_attr_scalar_int64(hid_t obj_id, const char * name, int64_t val)
{
  hid_t space_id = H5Screate(H5S_SCALAR);
  hid_t attr_id = H5Acreate2(obj_id, name, H5T_NATIVE_INT64, space_id, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr_id, H5T_NATIVE_INT64, &val);
  H5Aclose(attr_id);
  H5Sclose(space_id);
}

// =========================================================================================
// =========================================================================================
void
write_h5_attr_string(hid_t obj_id, const char * name, const std::string & str)
{
  hid_t space_id = H5Screate(H5S_SCALAR);
  hid_t type_id = H5Tcopy(H5T_C_S1);
  H5Tset_size(type_id, str.size());
  H5Tset_strpad(type_id, H5T_STR_NULLPAD);
  H5Tset_cset(type_id, H5T_CSET_ASCII);
  hid_t attr_id = H5Acreate2(obj_id, name, type_id, space_id, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr_id, type_id, str.c_str());
  H5Aclose(attr_id);
  H5Tclose(type_id);
  H5Sclose(space_id);
}

#endif // KALYPSSO_CORE_USE_HDF5

} // namespace core

} // namespace kalypsso
