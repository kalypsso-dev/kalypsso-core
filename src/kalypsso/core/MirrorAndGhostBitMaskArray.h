// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorAndGhostBitMaskArray.h
 *
 * Contains a class to compute and store bit mask arrays for mirror and ghost quadrants, used to
 * determine MPI ghost exchange patterns.
 */
#ifndef KALYPSSO_CORE_MIRRORANDGHOSTBITMASKARRAY_H_
#define KALYPSSO_CORE_MIRRORANDGHOSTBITMASKARRAY_H_

#include <Kokkos_Macros.hpp>
#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost, DataArrayGhostedBlock<dim, device_t>
#include <kalypsso/core/utils_block.h> // for definition of type block_size_t and shift_t
#include <kalypsso/core/brick_utils.h> // for definition of type brick_size_t
#include <kalypsso/core/MeshMap.h> // for orchard_key_view_t, amr_map_t and access to mirror keys
#include <kalypsso/core/MirrorQuadrantUtilsMetadata.h>
#include <kalypsso/core/NeighborConnectivity.h>
#include <kalypsso/core/Box.h>

#include <../better-enums/enum.h>

namespace kalypsso
{

namespace core
{

// clang-format off
/**
 * An enum type to represent all possible ghost shapes types for creating a bit mask.
 *
 * When type is
 * - CELL_CENTER : all cell in the mirror block is individually evaluated to know if is it participating the MPI communication
 * - FLUX_X : only one face participate to communication (either left or right along X axis depending on the position of the MPI neighbor)
 */
BETTER_ENUM(MirrorAndGhostBitMaskArrayType, uint8_t,
            CELL_CENTER = 0,
            FLUX_X = 1,
            FLUX_Y = 2,
            FLUX_Z = 3)
// clang-format on

// clang-format off
/**
 * An enum type to represent all possible ghost shapes types for creating a MirrorBitMask.
 */
BETTER_ENUM(BitMask,
            uint8_t,
            MIRROR = 0,
            GHOST = 1)
// clang-format on


// ====================================================================
// ====================================================================
// ====================================================================
/**
 * Configuration of a mirror / ghost bit mask pattern.
 */
template <size_t dim>
struct MirrorAndGhostBitMaskConfig
{
  MirrorAndGhostBitMaskConfig(size_t                         mirror_bit_mask_id_,
                              block_size_t<dim> const &      block_sizes_,
                              shift_t<dim> const &           shift_,
                              block_size_t<dim> const &      cell_ghost_sizes_,
                              MirrorAndGhostBitMaskArrayType type_)
    : mirror_bit_mask_id(mirror_bit_mask_id_)
    , block_sizes(block_sizes_)
    , shift(shift_)
    , cell_ghost_sizes(cell_ghost_sizes_)
    , type(type_)
    , offset({ 0, 0 })
    , size({ 0, 0 })
  {}

  //! bit mask id (key to retrieve a given mask among others)
  size_t mirror_bit_mask_id;

  //! block sizes (same as in DataArrayGhostedBlock)
  block_size_t<dim> block_sizes;

  //! ghost cell pattern shift (same as in DataArrayGhostedBlock)
  shift_t<dim> shift;

  //! ghost cell pattern sizes (same as in DataArrayGhostedBlock)
  block_size_t<dim> cell_ghost_sizes;

  //! type of bit mask array
  MirrorAndGhostBitMaskArrayType type;

  //! offset within storage at which the bit mask array starts (one for mirror, another for ghost)
  Kokkos::Array<size_t, 2> offset;

  //! size (in bytes)
  Kokkos::Array<size_t, 2> size;

  //! number of elements (equal to the number of cells when dealing with cell-centered data) per
  //! mirror (or ghost) quadrant
  KOKKOS_INLINE_FUNCTION
  size_t
  num_elements_per_quadrant() const
  {
    return static_cast<size_t>(Kokkos::dim_prod(block_sizes));
  }

  //! number of bytes per mirror (or ghost) quadrant
  KOKKOS_INLINE_FUNCTION
  size_t
  num_bytes_per_quadrant() const
  {
    return ((num_elements_per_quadrant() + 7) / 8);
  }

  //! bit mask size in number of elements
  KOKKOS_INLINE_FUNCTION
  size_t
  bit_mask_size(size_t num_mirror_quadrants) const
  {
    return num_elements_per_quadrant() * num_mirror_quadrants;
  }

  //! bit mask size in bytes (for memory allocation)
  KOKKOS_INLINE_FUNCTION
  size_t
  bit_mask_size_in_bytes(size_t num_mirror_quadrants) const
  {
    return num_bytes_per_quadrant() * num_mirror_quadrants;
  }

  //! print config
  void
  print() const
  {
    if constexpr (dim == 2)
    {
      KALYPSSO_INFO("Bit mask array config #{} offset_mirror={} size_mirror={} offset_ghost={} "
                    "size_ghost={} block_size= {} {} type={}",
                    mirror_bit_mask_id,
                    offset[BitMask::MIRROR],
                    size[BitMask::MIRROR],
                    offset[BitMask::GHOST],
                    size[BitMask::GHOST],
                    block_sizes[IX],
                    block_sizes[IY],
                    type._to_string());
    }
    else if constexpr (dim == 3)
    {
      KALYPSSO_INFO("Bit mask array config #{} offset_mirror={} size_mirror={} offset_ghost={} "
                    "size_ghost={} block_size= {} {} {} type={}",
                    mirror_bit_mask_id,
                    offset[BitMask::MIRROR],
                    size[BitMask::MIRROR],
                    offset[BitMask::GHOST],
                    size[BitMask::GHOST],
                    block_sizes[IX],
                    block_sizes[IY],
                    block_sizes[IZ],
                    type._to_string());
    }
  }

}; // struct MirrorAndGhostBitMaskConfig

// ====================================================================
// ====================================================================
/**
 * Make a box associated to a neighbor key (in p4est vertex space coordinates).
 *
 * \param[in] key current (quadrant) key
 * \param[in] neigh_key neighbor (quadrant) key
 * \param[in] config mirror bit mask config
 * \param[in] dir direction associated with the neighbor
 * \param[in] brick_sizes brick sizes
 * \param[in] is_brick_periodic array of boolean indicating if periodic border conditions are
 * applied
 *
 * \note direction may be used when periodic border conditions are used to check if the neighbor is
 * actually on the other side of the domain
 */
template <size_t dim>
KOKKOS_FUNCTION auto
make_neighbor_quadrant_ghost_box(key_t const &                            key,
                                 key_t const &                            neigh_key,
                                 MirrorAndGhostBitMaskConfig<dim> const & config,
                                 Kokkos::Array<int8_t, dim> const &       dir,
                                 brick_size_t<dim> const &                brick_sizes,
                                 Kokkos::Array<bool, dim> const & is_brick_periodic) -> Box<dim>;

// ====================================================================
// ====================================================================
// ====================================================================
/**
 * \class MirrorAndGhostBitMaskArray
 *
 * \brief Compute and store an array of mirror bit mask.
 *
 * Here the purpose is to ease filling ghost cells in a DataArrayGhostedBlock. Filling ghost cell
 * data may require accessing data from a neighbor octant, that may actually be a MPI ghost octant.
 * In the legacy version of MeshGhostExchanger, the entire mirror block data are transferred by MPI
 * communications. In this class we compute precisely for each mirror octant the exact data subset
 * that need to be transferred for filling a DataArrayGhostedBlock with a given ghost shape.
 *
 * A mirror bit mask is itself an array containing one bit per cell per mirror octant
 * indicating if the cell data should be included in the MPI message sent to the neighbor MPI
 * process, which rank is associated to the given mirror octant (as defined in p4est). The precise
 * mirror bit mask is determined by a ghost stencil pattern (associated to a given
 * DataArrayGhostedBlock shape)
 *
 * Bits are packed from the least significant bit of each byte, elements being ordered as in
 * cellindex_to_coord with the mask block sizes: element 8*b + i of a mirror octant corresponds
 * to bit i of byte b of its bit mask.
 *
 * A ghost stencil pattern is a structure containing:
 * - a block size array corresponding to the number of cells per block / octant for each direction
 * - a ghosted shape size as specified in DataArrayGhostedBlock (ghosted size and a shift)
 *
 * A numerical scheme may required different ghost stencil pattern (and so different MPI
 * communication buffer sizes).
 *
 * For example, in the MUSCL-Hancock finite volume scheme, at the beginning of a time step, we will
 * use 2 ghost cells all around the block of cells, so that the second order scheme can applied in
 * all owned block; at the end of the time step, right before the update, Riemann fluxes at
 * non-conforming interface must be exchanged by MPI, but here we can use a stencil containing ghost
 * only along X-faces when update with X-fluxes, and the same for all other direction (Y and Z). The
 * amount of data sent is very different, we aim at precisely determining which data should
 * participate in the MPI data exchange.
 *
 * That is why current class implement an array of mirror bit mask, one bit mask per type of MPI
 * communication.
 *
 */
template <size_t dim, typename device_t>
class MirrorAndGhostBitMaskArray
{
public:
  using exec_space = typename device_t::execution_space;

  using storage_t = uint8_t;

  using bit_mask_view_t =
    Kokkos::View<storage_t *, device_t, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using bit_mask_offsets_view_t =
    Kokkos::View<size_t *, device_t, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

private:
  //! parallel environment (for device use)
  ParallelEnvDevice const m_par_env_dev;

  //! parallel environment (for host use)
  ParallelEnv const & m_par_env;

  //! config map (input parameter)
  ConfigMap const & m_config_map;

  //! raw storage for all mirror bit mask
  DataArray<storage_t, device_t> m_storage_mirror;

  //! raw storage for all ghost bit mask
  DataArray<storage_t, device_t> m_storage_ghost;

  //! offsets into the packed mirror MPI messages, one per byte of m_storage_mirror plus a
  //! sentinel: entry i is the number of active elements (cumulative bit count) in the first i
  //! bytes of the mirror bit masks
  DataArray<size_t, device_t> m_storage_mirror_byte_offsets;

  //! offsets into the packed ghost MPI messages, one per byte of m_storage_ghost plus a
  //! sentinel: entry i is the number of active elements (cumulative bit count) in the first i
  //! bytes of the ghost bit masks
  DataArray<size_t, device_t> m_storage_ghost_byte_offsets;

  //! number of bit mask
  size_t m_num_bit_mask;

  //! array of MirrorAndGhostBitMaskConfig (should be rare to have more than 8 configs)
  DataArray<MirrorAndGhostBitMaskConfig<dim>, device_t> m_mirror_bit_mask_configs;

  //! host mirror of the bit mask configs
  DataArray<MirrorAndGhostBitMaskConfig<dim>, kalypsso::HostDevice> m_mirror_bit_mask_configs_host;

  //! array of number of mirror elements for each mask. Used to derive the amount of memory to
  //! allocate for the send buffer in MPI operations.
  DataArray<size_t, device_t> m_num_elements_mirror;

  //! same as m_num_elements_mirror but on host
  DataArray<size_t, HostDevice> m_num_elements_mirror_host;

  //! array of number of mirror elements for each mask and each MPI proc. Used the determine the
  //! range of elements to send (MPI)
  DataArray<size_t, device_t> m_num_elements_mirror_per_mpi_proc;

  //! same as m_num_elements_mirror_per_mpi_proc on host
  DataArray<size_t, HostDevice> m_num_elements_mirror_per_mpi_proc_host;

  //! array of offset of mirror elements for each mask and each MPI proc. Used the determine the
  //! range of elements to send (MPI)
  DataArray<size_t, device_t> m_offset_elements_mirror_per_mpi_proc;

  //! same as m_offset_elements_mirror_per_mpi_proc on host
  DataArray<size_t, HostDevice> m_offset_elements_mirror_per_mpi_proc_host;

  //! array of number of ghost elements for each mask. Use to derive the amount of memory to
  //! allocate when exchanging MPI user data (receive operation).
  DataArray<size_t, device_t> m_num_elements_ghost;

  //! same as m_num_elements_ghost but on host
  DataArray<size_t, HostDevice> m_num_elements_ghost_host;

  //! array of number of ghost elements for each mask and each MPI proc. Used the determine the
  //! range of elements to receive (MPI)
  DataArray<size_t, device_t> m_num_elements_ghost_per_mpi_proc;

  //! same as m_num_elements_ghost_per_mpi_proc on host
  DataArray<size_t, HostDevice> m_num_elements_ghost_per_mpi_proc_host;

  //! array of offset of ghost elements for each mask and each MPI proc. Used the determine the
  //! range of elements to receive (MPI)
  DataArray<size_t, device_t> m_offset_elements_ghost_per_mpi_proc;

  //! same as m_offset_elements_ghost_per_mpi_proc on host
  DataArray<size_t, HostDevice> m_offset_elements_ghost_per_mpi_proc_host;

  /**
   * Reset configuration and memory.
   *
   * Here we do multiple things:
   * - recompute mask's offset and mask's size for all masks, update mask configuration on host
   * - copy mask configurations on device
   * - resize storage (mirror and ghost)
   *
   * \param[in] num_mirrors number of mirror quadrants
   * \param[in] num_ghosts number of ghost quadrants
   */
  void
  reset(size_t num_mirrors, size_t num_ghosts);

  /**
   * MPI exchange mirror/ghost bit mask.
   *
   * MPI exchanges are done in place, no additional memory allocation.
   *
   */
  void
  exchange_all_masks(AMRmesh<dim> const & amr_mesh);

  //! This struct is only defined as way to protect some public API to be called inadvertently
  //! this is the passkey idiom
public:
  struct InternalToken
  {
  private:
    explicit InternalToken() = default;
    friend class MirrorAndGhostBitMaskArray;
  };

public:
  //! constructor
  MirrorAndGhostBitMaskArray(ParallelEnv const & par_env, ConfigMap const & config_map)
    : m_par_env(par_env)
    , m_par_env_dev(par_env)
    , m_config_map(config_map)
    , m_storage_mirror("MirrorAndGhostBitMaskArray_storage_mirror", 0)
    , m_storage_ghost("MirrorAndGhostBitMaskArray_storage_ghost", 0)
    , m_storage_mirror_byte_offsets("MirrorAndGhostBitMaskArray_storage_mirror_byte_offsets", 0)
    , m_storage_ghost_byte_offsets("MirrorAndGhostBitMaskArray_storage_ghost_byte_offsets", 0)
    , m_num_bit_mask(0)
    , m_mirror_bit_mask_configs("MirrorAndGhostBitMaskConfigs", 8)
    , m_mirror_bit_mask_configs_host("MirrorAndGhostBitMaskConfigs_host", 8)
    , m_num_elements_mirror("num_elements_mirror", 0)
    , m_num_elements_mirror_host("num_elements_mirror_host", 0)
    , m_num_elements_mirror_per_mpi_proc("num_elements_mirror_per_mpi_proc", 0)
    , m_num_elements_mirror_per_mpi_proc_host("num_elements_mirror_per_mpi_proc_host", 0)
    , m_offset_elements_mirror_per_mpi_proc("offset_elements_mirror_per_mpi_proc", 0)
    , m_offset_elements_mirror_per_mpi_proc_host("offset_elements_mirror_per_mpi_proc_host", 0)
    , m_num_elements_ghost("num_elements_ghost", 0)
    , m_num_elements_ghost_host("num_elements_ghost_host", 0)
    , m_num_elements_ghost_per_mpi_proc("num_elements_ghost_per_mpi_proc", 0)
    , m_num_elements_ghost_per_mpi_proc_host("num_elements_ghost_per_mpi_proc_host", 0)
    , m_offset_elements_ghost_per_mpi_proc("offset_elements_ghost_per_mpi_proc", 0)
    , m_offset_elements_ghost_per_mpi_proc_host("offset_elements_ghost_host_per_mpi_proc", 0){};

  //! destructor
  ~MirrorAndGhostBitMaskArray() = default;

  // =========================================================================
  // =========================================================================
  auto
  allocated_size_in_bytes() const -> uint64_t
  {
    uint64_t total = 0;
    total += m_storage_mirror.allocated_size_in_bytes();
    total += m_storage_ghost.allocated_size_in_bytes();
    total += m_storage_mirror_byte_offsets.allocated_size_in_bytes();
    total += m_storage_ghost_byte_offsets.allocated_size_in_bytes();
    total += m_num_elements_mirror.allocated_size_in_bytes();
    total += m_num_elements_mirror_per_mpi_proc.allocated_size_in_bytes();
    total += m_num_elements_ghost.allocated_size_in_bytes();
    total += m_num_elements_ghost_per_mpi_proc.allocated_size_in_bytes();
    return total;
  }

  /**
   * Register a cell-center mirror bit mask associated to a given ghost pattern.
   *
   * Here we all register a bit mask array (i.e. create a new entry in array of configurations).
   * Memory allocation for storage is done in reset.
   *
   * \param[in] block size
   * \param[in] shift ghost pattern origin (lower left corner in cell coordinates)
   * \param[in] cell_ghost_sizes ghost cell pattern sizes
   * \param[in] mirror_bit_mask_type
   */
  size_t
  register_mirror_bit_mask(block_size_t<dim> const &      block_sizes,
                           shift_t<dim> const &           shift,
                           block_size_t<dim> const &      cell_ghost_sizes,
                           MirrorAndGhostBitMaskArrayType mirror_bit_mask_type);

  /**
   * Register a mirror bit mask associated to a type of mask (e.g. FLUX_X).
   *
   * \param[in] block size
   * \param[in] mirror_bit_mask_type
   */
  size_t
  register_mirror_bit_mask(block_size_t<dim> const &              block_sizes,
                           MirrorAndGhostBitMaskArrayType const & mirror_bit_mask_type);

  /**
   * Get mask config.
   */
  auto
  mask_config(size_t mirror_bit_mask_id) const
  {
    return m_mirror_bit_mask_configs_host(mirror_bit_mask_id);
  }

  /**
   * Recompute a mirror bit mask (after AMR cycle, the list of mirror octant changed).
   *
   * This member is intended to be called inside update_all_masks, which is responsible for resizing
   * storage. It should be a private member of this class, but nvcc compiler doesn't allow private
   * member to define Kokkos Lambda's
   *
   * \param[in] mesh_map to get access to orchard keys (as kokkos view) and amr_mesh_info
   * \param[in] mirror_quad_metadata mirror quad neighborhood connectivity information
   * \param[in] mirror_bit_mask_id identifies the bit mask array to update
   */
  void
  update_mask(InternalToken,
              MeshMap<dim, device_t> const &                     mesh_map,
              MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_quad_metadata,
              NeighborConnectivity<dim, device_t> const &        mirror_connectivity,
              size_t                                             mirror_bit_mask_id);

  /**
   * Recompute all mirror bit mask (after AMR cycle, the list of mirror octant changed)
   *
   * \param[in] mesh_map to get access to orchard keys (as kokkos view) and amr_mesh_info
   * \param[in] mirror_quad_metadata mirror quad neighborhood connectivity information
   *
   */
  void
  update_all_masks(MeshMap<dim, device_t> const &                     mesh_map,
                   AMRmesh<dim> const &                               amr_mesh,
                   MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_quad_metadata,
                   NeighborConnectivity<dim, device_t> const &        mirror_connectivity);

  /**
   * Update the element offsets into the packed mirror and ghost MPI messages (considered as
   * private API).
   */
  void update_mask_byte_offsets(InternalToken);

  /**
   * Return the number of bit masks.
   */
  auto
  num_bit_mask() const
  {
    return m_num_bit_mask;
  }

  /**
   * Return a valid bit mask array for mirror quadrants (unmanaged kokkos view on device)
   *
   * \param[in] mirror_bit_mask_id identifies the bit mask array to update
   */
  auto
  get_mirror_bit_mask(size_t bit_mask_id) const -> bit_mask_view_t
  {
    KOKKOS_ASSERT((bit_mask_id < m_num_bit_mask) && "Invalid value for bit_mask_id");

    if (m_storage_mirror.size())
    {
      KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::MIRROR] <
                      m_storage_mirror.size() &&
                    "Invalid storage size (mirror)");
    }

    KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::MIRROR] +
                      m_mirror_bit_mask_configs_host(bit_mask_id).size[BitMask::MIRROR] <=
                    m_storage_mirror.size() &&
                  "Invalid storage size (mirror)");

    return bit_mask_view_t(m_storage_mirror.data() +
                             m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::MIRROR],
                           m_mirror_bit_mask_configs_host(bit_mask_id).size[BitMask::MIRROR]);
  }

  /**
   * Return sub-array of bit mask values associated to mirrors of given MPI process.
   */
  auto
  get_mirror_bit_mask(size_t               bit_mask_id,
                      AMRmesh<dim> const & amr_mesh,
                      size_t               iproc) const -> bit_mask_view_t
  {
    const auto nmirrors = amr_mesh.local_num_mirrors(iproc);
    const auto mirror_proc_offset = amr_mesh.ghost()->mirror_proc_offsets[iproc];

    const auto size_in_bytes =
      m_mirror_bit_mask_configs_host(bit_mask_id).bit_mask_size_in_bytes(nmirrors);

    const auto offset_in_bytes =
      m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::MIRROR] +
      mirror_proc_offset * m_mirror_bit_mask_configs_host(bit_mask_id).bit_mask_size_in_bytes(1);

    return bit_mask_view_t(m_storage_mirror.data() + offset_in_bytes, size_in_bytes);
  }

  /**
   * Return a valid bit mask array for ghost quadrants (unmanaged kokkos view on device)
   *
   * \param[in] bit_mask_id identifies the bit mask array to update
   */
  auto
  get_ghost_bit_mask(size_t bit_mask_id) const -> bit_mask_view_t
  {
    KOKKOS_ASSERT((bit_mask_id < m_num_bit_mask) && "Invalid value for bit_mask_id");

    if (m_storage_ghost.size())
    {
      KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::GHOST] <
                      m_storage_ghost.size() &&
                    "Invalid storage size (mirror)");
    }

    KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::GHOST] +
                      m_mirror_bit_mask_configs_host(bit_mask_id).size[BitMask::GHOST] <=
                    m_storage_ghost.size() &&
                  "Invalid storage size (mirror)");

    return bit_mask_view_t(m_storage_ghost.data() +
                             m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::GHOST],
                           m_mirror_bit_mask_configs_host(bit_mask_id).size[BitMask::GHOST]);
  }

  /**
   * Return sub-array of bit mask values associated to ghost quadrants of given MPI process.
   */
  auto
  get_ghost_bit_mask(size_t               bit_mask_id,
                     AMRmesh<dim> const & amr_mesh,
                     size_t               iproc) const -> bit_mask_view_t
  {
    const auto nghosts = amr_mesh.local_num_ghosts(iproc);
    const auto ghost_proc_offset = amr_mesh.ghost()->proc_offsets[iproc];

    const auto size_in_bytes =
      m_mirror_bit_mask_configs_host(bit_mask_id).bit_mask_size_in_bytes(nghosts);

    const auto offset_in_bytes =
      m_mirror_bit_mask_configs_host(bit_mask_id).offset[BitMask::GHOST] +
      ghost_proc_offset * m_mirror_bit_mask_configs_host(bit_mask_id).bit_mask_size_in_bytes(1);

    return bit_mask_view_t(m_storage_ghost.data() + offset_in_bytes, size_in_bytes);
  }

  /**
   * Return the array of element offsets into the packed mirror MPI messages associated to a
   * given mask id (unmanaged kokkos view on device): entry i is the number of active elements in
   * the first i bytes of the mask storage
   *
   * \param[in] mask_id identifies a bit mask array
   */
  auto
  get_mirror_bit_mask_byte_offsets(size_t mask_id) const -> bit_mask_offsets_view_t
  {
    KOKKOS_ASSERT((mask_id < m_num_bit_mask) && "Invalid value for bit_mask_id");

    if (m_storage_mirror.size() > 0)
    {
      KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::MIRROR] <
                      m_storage_mirror.size() &&
                    "Invalid storage size (mirror)");
    }

    KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::MIRROR] +
                      m_mirror_bit_mask_configs_host(mask_id).size[BitMask::MIRROR] <=
                    m_storage_mirror.size() &&
                  "Invalid storage size (mirror)");

    return bit_mask_offsets_view_t(
      m_storage_mirror_byte_offsets.data() +
        m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::MIRROR],
      m_mirror_bit_mask_configs_host(mask_id).size[BitMask::MIRROR]);
  }

  /**
   * Return the array of element offsets into the packed ghost MPI messages associated to a
   * given mask id (unmanaged kokkos view on device): entry i is the number of active elements in
   * the first i bytes of the mask storage
   *
   * \param[in] mask_id identifies a bit mask array
   */
  auto
  get_ghost_bit_mask_byte_offsets(size_t mask_id) const -> bit_mask_offsets_view_t
  {
    KOKKOS_ASSERT((mask_id < m_num_bit_mask) && "Invalid value for bit_mask_id");

    if (m_storage_ghost.size() > 0)
    {
      KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::GHOST] <
                      m_storage_ghost.size() &&
                    "Invalid storage size (ghost)");
    }

    KOKKOS_ASSERT(m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::GHOST] +
                      m_mirror_bit_mask_configs_host(mask_id).size[BitMask::GHOST] <=
                    m_storage_ghost.size() &&
                  "Invalid storage size (ghost)");

    return bit_mask_offsets_view_t(m_storage_ghost_byte_offsets.data() +
                                     m_mirror_bit_mask_configs_host(mask_id).offset[BitMask::GHOST],
                                   m_mirror_bit_mask_configs_host(mask_id).size[BitMask::GHOST]);
  }

  /**
   * Get total number of elements (cells or face fluxes) aggregated over all mirror quadrants for a
   * given mask
   */
  auto
  get_mirror_num_elements(size_t mask_id) const -> size_t
  {
    return m_num_elements_mirror_host(mask_id);
  }

  /**
   * Get total number of elements (cells or face fluxes) aggregated over all ghost quadrants for a
   * given mask
   */
  auto
  get_ghost_num_elements(size_t mask_id) const -> size_t
  {
    return m_num_elements_ghost_host(mask_id);
  }

  /**
   * Get total number of elements (cells or face fluxes) aggregated over all mirror quadrants
   * (associated to a given MPI proc) for a given mask
   */
  auto
  get_mirror_num_elements_per_mpi_proc(size_t mask_id, size_t i_proc) const -> size_t
  {
    auto const num_procs = m_par_env.size();
    return m_num_elements_mirror_per_mpi_proc_host(i_proc + num_procs * mask_id);
  }

  /**
   * Get total number of elements (cells or face fluxes) aggregated over all ghost quadrants
   * (associated to a given MPI proc) for a given mask
   */
  auto
  get_ghost_num_elements_per_mpi_proc(size_t mask_id, size_t i_proc) const -> size_t
  {
    auto const num_procs = m_par_env.size();
    return m_num_elements_ghost_per_mpi_proc_host(i_proc + num_procs * mask_id);
  }

  /**
   * Get offset to first element (cells or face fluxes) aggregated over all mirror quadrants
   * (associated to a given MPI proc) for a given mask
   */
  auto
  get_mirror_offset_elements_per_mpi_proc(size_t mask_id, size_t i_proc) const -> size_t
  {
    auto const num_procs = m_par_env.size();
    return m_offset_elements_mirror_per_mpi_proc_host(i_proc + num_procs * mask_id);
  }

  /**
   * Get offset to first element (cells or face fluxes) aggregated over all ghost quadrants
   * (associated to a given MPI proc) for a given mask
   */
  auto
  get_ghost_offset_elements_per_mpi_proc(size_t mask_id, size_t i_proc) const -> size_t
  {
    auto const num_procs = m_par_env.size();
    return m_offset_elements_ghost_per_mpi_proc_host(i_proc + num_procs * mask_id);
  }

}; // class MirrorAndGhostBitMaskArray

// explicit template instantiation
extern template class MirrorAndGhostBitMaskArray<2, kalypsso::DefaultDevice>;
extern template class MirrorAndGhostBitMaskArray<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_MIRRORANDGHOSTBITMASKARRAY_H_
