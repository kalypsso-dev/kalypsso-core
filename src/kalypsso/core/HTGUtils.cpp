// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file HTGUtils.cpp
 */
#include <kalypsso/core/HTGUtils.h>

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

    const int      forest_max_level = tree->maxlevel;
    const uint32_t htg_max_level = static_cast<uint32_t>(forest_max_level + log2_block_size);

    p4est::topidx_t      v0 = forest->connectivity->tree_to_vertex[NB_CHILDREN * t + 0];
    std::array<int, dim> tree_ix{};
    for (size_t d = 0; d < dim; ++d)
    {
      tree_ix[d] = static_cast<int>(
        std::llround(forest->connectivity->vertices[3 * static_cast<size_t>(v0) + d]));
    }

    if constexpr (dim == 2)
    {
      skel.tree_ids.push_back(static_cast<int64_t>(tree_ix[IX] + brick_sizes[IX] * tree_ix[IY]));
    }
    else if constexpr (dim == 3)
    {
      skel.tree_ids.push_back(static_cast<int64_t>(
        tree_ix[IX] + brick_sizes[IX] * (tree_ix[IY] + brick_sizes[IY] * tree_ix[IZ])));
    }
    skel.depth_per_tree.push_back(htg_max_level + 1);

    using CoordKey_t = Kokkos::Array<p4est::qcoord_t, dim>;

    std::vector<std::vector<CoordKey_t>> active_nodes(static_cast<size_t>(forest_max_level) + 1);
    std::vector<std::vector<bool>>       is_internal(static_cast<size_t>(forest_max_level) + 1);
    std::vector<std::vector<size_t>> global_leaf_at_node(static_cast<size_t>(forest_max_level) + 1);

    std::vector<CoordKey_t> last_ancestor(static_cast<size_t>(forest_max_level) + 1);
    std::vector<bool>       has_last(static_cast<size_t>(forest_max_level + 1), false);

    // visit all leaf and non-leaf (aka internal) octree nodes
    // and fill arrays active_nodes, is_internal and global_leaf_at_node
    for (size_t i = 0; i < num_leaves; ++i)
    {
      const quadrant_t * q = p4est::Wrapper<dim>::quadrant_array_index(&tree->quadrants, i);
      const size_t       q_level = static_cast<size_t>(q->level);
      size_t             g_leaf = leaf_global_counter + i;

      for (size_t level = 0; level <= q_level; ++level)
      {
        const uint32_t shift =
          static_cast<uint32_t>(p4est::Wrapper<dim>::MAXLEVEL) - static_cast<uint32_t>(level);

        CoordKey_t ancestor{};
        ancestor[IX] = q->x >> shift;
        ancestor[IY] = q->y >> shift;
        if constexpr (dim == 3)
        {
          ancestor[IZ] = q->z >> shift;
        }

        if (!has_last[level] || ancestor != last_ancestor[level])
        {
          last_ancestor[level] = ancestor;
          has_last[level] = true;
          active_nodes[level].push_back(ancestor);
          is_internal[level].push_back(level < q_level);
          global_leaf_at_node[level].push_back(g_leaf);
        }
      }
    }
    leaf_global_counter += num_leaves;

    std::vector<SubdividedNode<dim>> current_parents;
    std::vector<size_t>              child_cursors(static_cast<size_t>(forest_max_level) + 1, 0);

    // process level 0 : tree t root
    skel.cells_per_depth.push_back(1);
    local_mask_unpacked.push_back(0);
    CoordKey_t zero_coords{};

    if (is_internal[0][0])
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(1);
      current_parents.push_back({ false, zero_coords, 0, 0, false });
    }
    else if (log2_block_size > 0)
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(1);
      current_parents.push_back({ true, zero_coords, global_leaf_at_node[0][0], 1, true });
    }
    else
    {
      if (0 < htg_max_level)
        local_bits_unpacked.push_back(0);
      host_leaf_offsets[global_leaf_at_node[0][0]] = current_cell_offset;
    }
    current_cell_offset += 1;

    // process level l in (1 .. htg_max_level)
    for (uint32_t l = 1; l <= htg_max_level; ++l)
    {
      std::vector<SubdividedNode<dim>> next_parents;
      int64_t                          count_at_level = 0;

      for (const auto & parent : current_parents)
      {
        if (!parent.is_block_internal)
        {
          for (int c = 0; c < NB_CHILDREN; ++c)
          {
            CoordKey_t expected_child{};
            for (size_t d = 0; d < dim; ++d)
            {
              int delta = (c >> d) & 1;
              expected_child[d] = (parent.xyz[d] << 1) + delta;
            }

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
                next_parents.push_back(
                  { false, { expected_child[IX], expected_child[IY] }, 0, 0, false });
              }
              else if (log2_block_size > 0)
              {
                if (l < htg_max_level)
                  local_bits_unpacked.push_back(1);
                next_parents.push_back({ true, zero_coords, g_leaf_idx, 1, true });
              }
              else
              {
                if (l < htg_max_level)
                  local_bits_unpacked.push_back(0);
                host_leaf_offsets[g_leaf_idx] = current_cell_offset;
              }
            }
            else
            {
              if (l < htg_max_level)
                local_bits_unpacked.push_back(0);
              local_mask_unpacked.push_back(1);
            }
            current_cell_offset += 1;
          } // for c
        }
        else
        {
          for (int c = 0; c < NB_CHILDREN; ++c)
          {
            count_at_level++;
            local_mask_unpacked.push_back(0);
            bool is_first = parent.is_first_leaf_of_block && (c == 0);

            if (parent.sub_level < log2_block_size)
            {
              if (l < htg_max_level)
                local_bits_unpacked.push_back(1);
              next_parents.push_back(
                { true, zero_coords, parent.global_leaf_idx, parent.sub_level + 1, is_first });
            }
            else
            {
              if (l < htg_max_level)
                local_bits_unpacked.push_back(0);
              if (is_first)
              {
                host_leaf_offsets[parent.global_leaf_idx] = current_cell_offset;
              }
            }
            current_cell_offset++;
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
    [[maybe_unused]] const auto shape = data.shape();
    assertm((shape[IX] == shape[IY]), "Block sizes must be the same in all directions");
    if constexpr (dim == 3)
    {
      assertm((shape[IX] == shape[IZ]), "Block sizes must be the same in all directions");
    }
  }

  const int log2_block_size = skel.log2_block_size;
  // const int N = 1 << log2_block_size;

  Kokkos::View<double *, device_t> device_cell_data("htg_device_cell_data", skel.total_htg_cells);
  Kokkos::deep_copy(device_cell_data, 0.0);

  if (skel.total_local_leaves > 0)
  {
    const auto leaf_offsets = skel.device_leaf_offsets;

    const auto   num_cells = static_cast<size_t>(data.num_cells());
    const size_t total_num_cells = skel.total_local_leaves * num_cells;
    Kokkos::RangePolicy<typename device_t::execution_space> policy(0, total_num_cells);

    Kokkos::parallel_for(
      "extract_field", policy, KOKKOS_LAMBDA(const size_t index) {
        const size_t i_oct = index / num_cells;
        const size_t i_cell = index - i_oct * num_cells;
        const auto   ijk = icell_to_icoord<dim>(static_cast<int32_t>(i_cell), data.shape()[IX]);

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

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
std::vector<double>
HTGUtils<dim, device_t>::extract_leaf_levels_to_htg_bfs(HTGSkeleton<dim, device_t> const & skel,
                                                        MeshMap<dim, device_t> const &     mesh_map,
                                                        size_t block_size)
{

  const int log2_block_size = skel.log2_block_size;

  Kokkos::View<double *, device_t> device_cell_data("htg_device_cell_data", skel.total_htg_cells);
  Kokkos::deep_copy(device_cell_data, 0.0);

  const auto orchard_keys = mesh_map.orchard_keys_host();

  const auto num_cells_per_leaf =
    dim == 2 ? block_size * block_size : block_size * block_size * block_size;

  if (skel.total_local_leaves > 0)
  {
    const auto leaf_offsets = skel.device_leaf_offsets;

    const size_t total_num_cells = skel.total_local_leaves * num_cells_per_leaf;
    Kokkos::RangePolicy<typename device_t::execution_space> policy(0, total_num_cells);

    Kokkos::parallel_for(
      "extract_field", policy, KOKKOS_LAMBDA(const size_t index) {
        const size_t i_oct = index / num_cells_per_leaf;
        const size_t i_cell = index - i_oct * num_cells_per_leaf;
        const auto   ijk =
          icell_to_icoord<dim>(static_cast<int32_t>(i_cell), static_cast<int32_t>(block_size));

        const auto level = orchard_key_t<dim>::level(orchard_keys(i_oct));

        double val = static_cast<double>(level);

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

} // HTGUtils<dim, device_t>::extract_leaf_levels_to_htg_bfs

// explicit template instantiation
template struct HTGUtils<2, kalypsso::DefaultDevice>;
template struct HTGUtils<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso
