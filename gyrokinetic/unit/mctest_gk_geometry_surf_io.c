// Verify multi-rank rank-invariance of geo_surf{0,1,2}_*.gkyl writes and
// symmetric GKYL_GEOMETRY_FROMFILE reads across all 3 spatial directions
// on both CPU (mpi_comm) and GPU (nccl_comm / null_comm).
#define TEST_MPI
#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_comm.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_null_comm.h>
#include <gkyl_rect_decomp.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

#ifdef GKYL_HAVE_MPI
#include <gkyl_mpi_comm.h>
#include <mpi.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void
unlink_prefix_gkyl(const char *prefix)
{
  size_t plen = strlen(prefix);
  DIR *d = opendir(".");
  if (!d) {
    return;
  }
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    const char *nm = ent->d_name;
    size_t nlen = strlen(nm);
    if (nlen > plen + 5 && strncmp(nm, prefix, plen) == 0 && nm[plen] == '-' &&
        strcmp(nm + nlen - 5, ".gkyl") == 0) {
      unlink(nm);
    }
  }
  closedir(d);
}

static void
mapc2p_3d(double t, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2];
  // Field-aligned helical cylindrical map with non-trivial x, y, z surface metrics.
  double alpha = 0.15;
  double phi = y + alpha * z;
  fout[0] = x * cos(phi);
  fout[1] = x * sin(phi);
  fout[2] = z;
}

static void
bfield_3d(double t, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2];
  // Exact tangent e_3 = d(mapc2p)/dz scaled by spatially varying B0(x, y, z).
  double alpha = 0.15;
  double phi = y + alpha * z;
  double bscale = 1.0 + 0.12 * x + 0.07 * sin(y) + 0.15 * cos(z);
  fout[0] = -alpha * x * sin(phi) * bscale;
  fout[1] = alpha * x * cos(phi) * bscale;
  fout[2] = bscale;
}

static bool
double_bit_eq(double a, double b)
{
  return (isnan(a) && isnan(b)) || a == b;
}

static void
check_array_range_eq(
  const struct gkyl_array *ref, const struct gkyl_array *act, const struct gkyl_range *rng,
  const char *label
)
{
  TEST_ASSERT(ref->ncomp == act->ncomp);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(rng, iter.idx);
    const double *r = gkyl_array_cfetch(ref, idx);
    const double *a = gkyl_array_cfetch(act, idx);
    for (int c = 0; c < ref->ncomp; ++c) {
      TEST_CHECK_(
        double_bit_eq(r[c], a[c]), "%s idx=(%d,%d,%d) c=%d: ref=%.17g act=%.17g", label,
        iter.idx[0], iter.idx[1], iter.idx[2], c, r[c], a[c]
      );
    }
  }
}

static void
run_surf_io_test(int cut_dir, bool use_gpu)
{
  int rank = 0, nranks = 1;
#ifdef GKYL_HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#endif

#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    int ndev = 0;
    TEST_ASSERT(cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0);
    TEST_ASSERT(cudaSetDevice(rank % ndev) == cudaSuccess);
  }
#endif

  int cells[3] = {8, 8, 8};
  int cuts[3] = {1, 1, 1};
  if (cut_dir >= 0 && cut_dir < 3 && nranks > 1) {
    if (cells[cut_dir] < 2 * nranks) {
      cells[cut_dir] = 2 * nranks;
    }
    cuts[cut_dir] = nranks;
  }

  struct gkyl_range global_rng;
  gkyl_range_init(&global_rng, 3, (int[]){1, 1, 1}, cells);
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(3, cuts, &global_rng);
  struct gkyl_comm *comm = 0;
  if (use_gpu) {
#if defined(GKYL_HAVE_MPI) && defined(GKYL_HAVE_NCCL)
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){
      .mpi_comm = MPI_COMM_WORLD,
      .decomp = decomp,
      .device_set = true,
    });
#elif defined(GKYL_HAVE_MPI)
    // Multi-rank GPU sync in gyrokinetic apps requires NCCL (see gyrokinetic_comms.c).
    if (nranks > 1) {
      gkyl_rect_decomp_release(decomp);
      return;
    }
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp, .use_gpu = true});
#else
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp, .use_gpu = true});
#endif
  } else {
#ifdef GKYL_HAVE_MPI
    comm =
      gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});
#else
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp, .use_gpu = false});
#endif
  }

  // Unique prefix in CWD per mode & cut_dir (rank-0 pid broadcast so all ranks share one name).
  int pid = (int)getpid();
#ifdef GKYL_HAVE_MPI
  MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
  const char *mode_tag = use_gpu ? "dev" : "ho";
  char name_mp[128];
  snprintf(name_mp, sizeof(name_mp), "mctest_gsurf_%s_d%d_p%d", mode_tag, cut_dir, pid);

  struct gkyl_gk *inp = gkyl_calloc(1, sizeof(*inp));
  inp->cdim = 3;
  inp->lower[0] = 1.0;
  inp->lower[1] = -0.5;
  inp->lower[2] = -1.0;
  inp->upper[0] = 2.0;
  inp->upper[1] = 0.5;
  inp->upper[2] = 1.0;
  for (int d = 0; d < 3; ++d) {
    inp->cells[d] = cells[d];
    inp->parallelism.cuts[d] = cuts[d];
  }
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->geometry.geometry_id = GKYL_GEOMETRY_MAPC2P;
  inp->geometry.mapc2p = mapc2p_3d;
  inp->geometry.bfield_func = bfield_3d;
  inp->num_periodic_dir = 0;
  inp->num_species = 0;
  inp->field.zero_init_field = true;
  inp->field.is_static = true;
  inp->parallelism.use_gpu = use_gpu;
  inp->parallelism.comm = comm;
  snprintf(inp->name, sizeof(inp->name), "%s", name_mp);

  // 1. Construct analytical geometry (writes geo_surf{0,1,2}_*.gkyl via MPI/NCCL comm).
  gkyl_gyrokinetic_app *app_ref = gkyl_gyrokinetic_app_new(inp);
  TEST_ASSERT(app_ref != 0);

#ifdef GKYL_HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif

  // 2. Read back via GKYL_GEOMETRY_FROMFILE on the exact same multi-rank decomposition
  //    (exercises device arr_sync + gkyl_comm_array_sync when use_gpu == true).
  struct gkyl_gk *inp_ff = gkyl_calloc(1, sizeof(*inp_ff));
  *inp_ff = *inp;
  inp_ff->geometry.geometry_id = GKYL_GEOMETRY_FROMFILE;
  inp_ff->geometry.mapc2p = 0;
  inp_ff->geometry.bfield_func = 0;
  snprintf(inp_ff->geometry.geometry_path, sizeof(inp_ff->geometry.geometry_path), "./");

  gkyl_gyrokinetic_app *app_ff = gkyl_gyrokinetic_app_new(inp_ff);
  TEST_ASSERT(app_ff != 0);

  // 3. Verify local AND local_upper_ghost[dir] match bit-for-bit on every rank for all 3 dirs.
  const char *surf_names[11] = {"jacobgeo", "jacobtot_inv", "b_i",          "cmag",
                                "bmag",     "B3",           "normcurlbhat", "normals",
                                "lenr",     "bimpactangle", "deltats"};
  for (int dir = 0; dir < 3; ++dir) {
    struct gk_geom_surf *r = &app_ref->gk_geom->geo_surf[dir];
    struct gk_geom_surf *a = &app_ff->gk_geom->geo_surf[dir];
    const struct gkyl_array *refs[11] = {r->jacobgeo, r->jacobtot_inv, r->b_i,          r->cmag,
                                         r->bmag,     r->B3,           r->normcurlbhat, r->normals,
                                         r->lenr,     r->bimpactangle, r->deltats};
    const struct gkyl_array *acts[11] = {a->jacobgeo, a->jacobtot_inv, a->b_i,          a->cmag,
                                         a->bmag,     a->B3,           a->normcurlbhat, a->normals,
                                         a->lenr,     a->bimpactangle, a->deltats};
    for (int q = 0; q < 11; ++q) {
      TEST_CHECK(gkyl_array_is_cu_dev(refs[q]) == use_gpu);
      TEST_CHECK(gkyl_array_is_cu_dev(acts[q]) == use_gpu);
      const struct gkyl_array *ref_ho_view = refs[q];
      const struct gkyl_array *act_ho_view = acts[q];
      struct gkyl_array *ref_ho = 0;
      struct gkyl_array *act_ho = 0;
      if (use_gpu) {
        ref_ho = gkyl_array_new(GKYL_DOUBLE, refs[q]->ncomp, refs[q]->size);
        act_ho = gkyl_array_new(GKYL_DOUBLE, acts[q]->ncomp, acts[q]->size);
        gkyl_array_copy(ref_ho, refs[q]);
        gkyl_array_copy(act_ho, acts[q]);
        ref_ho_view = ref_ho;
        act_ho_view = act_ho;
      }
      char lbl[128];
      snprintf(
        lbl, sizeof(lbl), "gpu=%d cut=%d dir=%d %s local", (int)use_gpu, cut_dir, dir, surf_names[q]
      );
      check_array_range_eq(ref_ho_view, act_ho_view, &app_ref->local, lbl);
      snprintf(
        lbl, sizeof(lbl), "gpu=%d cut=%d dir=%d %s upper_ghost", (int)use_gpu, cut_dir, dir,
        surf_names[q]
      );
      check_array_range_eq(ref_ho_view, act_ho_view, &app_ref->local_upper_ghost[dir], lbl);
      if (use_gpu) {
        gkyl_array_release(ref_ho);
        gkyl_array_release(act_ho);
      }
    }
  }

#ifdef GKYL_HAVE_MPI
  // Ensure every rank finishes FROMFILE reads before rank 0 deletes temporary .gkyl files.
  MPI_Barrier(MPI_COMM_WORLD);
#endif

  // 4. On rank 0, write a 1-rank reference with null_comm and verify every geo_surf{0,1,2}_*.gkyl
  //    file written by multi-rank matches the 1-rank file bit-for-bit!
  if (rank == 0) {
    int cuts1[3] = {1, 1, 1};
    struct gkyl_rect_decomp *decomp1 = gkyl_rect_decomp_new_from_cuts(3, cuts1, &global_rng);
    struct gkyl_comm *comm1 =
      gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp1, .use_gpu = use_gpu});
    char name_1r[128];
    snprintf(name_1r, sizeof(name_1r), "mctest_gsurf1r_%s_d%d_p%d", mode_tag, cut_dir, pid);
    struct gkyl_gk *inp1 = gkyl_calloc(1, sizeof(*inp1));
    *inp1 = *inp;
    for (int d = 0; d < 3; ++d) {
      inp1->parallelism.cuts[d] = 1;
    }
    snprintf(inp1->name, sizeof(inp1->name), "%s", name_1r);
    inp1->parallelism.comm = comm1;
    gkyl_gyrokinetic_app *app_1r = gkyl_gyrokinetic_app_new(inp1);
    TEST_ASSERT(app_1r != 0);

    for (int dir = 0; dir < 3; ++dir) {
      for (int q = 0; q < 11; ++q) {
        char f_mp[256], f_1r[256];
        snprintf(f_mp, sizeof(f_mp), "%s-geo_surf%d_%s.gkyl", name_mp, dir, surf_names[q]);
        snprintf(f_1r, sizeof(f_1r), "%s-geo_surf%d_%s.gkyl", name_1r, dir, surf_names[q]);
        struct gkyl_rect_grid g_mp, g_1r;
        struct gkyl_array *arr_mp = gkyl_grid_array_new_from_file(&g_mp, f_mp);
        struct gkyl_array *arr_1r = gkyl_grid_array_new_from_file(&g_1r, f_1r);
        TEST_ASSERT(arr_mp != 0 && arr_1r != 0);
        TEST_ASSERT(arr_mp->size == arr_1r->size && arr_mp->ncomp == arr_1r->ncomp);
        for (long i = 0; i < (long)arr_mp->size; ++i) {
          const double *pm = gkyl_array_cfetch(arr_mp, i);
          const double *p1 = gkyl_array_cfetch(arr_1r, i);
          for (int c = 0; c < arr_mp->ncomp; ++c) {
            TEST_CHECK_(
              double_bit_eq(p1[c], pm[c]),
              "file mismatch gpu=%d cut=%d dir=%d %s cell=%ld c=%d: 1r=%.17g mp=%.17g",
              (int)use_gpu, cut_dir, dir, surf_names[q], i, c, p1[c], pm[c]
            );
          }
        }
        gkyl_array_release(arr_mp);
        gkyl_array_release(arr_1r);
      }
    }

    gkyl_gyrokinetic_app_release(app_1r);
    gkyl_free(inp1);
    gkyl_comm_release(comm1);
    gkyl_rect_decomp_release(decomp1);

    // Clean up temporary geometry files without forking inside a CUDA process.
    unlink_prefix_gkyl(name_mp);
    unlink_prefix_gkyl(name_1r);
  }

#ifdef GKYL_HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  gkyl_gyrokinetic_app_release(app_ff);
  gkyl_gyrokinetic_app_release(app_ref);
  gkyl_free(inp_ff);
  gkyl_free(inp);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    TEST_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
  }
#endif
}

static void
test_gk_geometry_surf_io_z_cut_ho(void)
{
  run_surf_io_test(2, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_gk_geometry_surf_io_z_cut_dev(void)
{
  run_surf_io_test(2, true);
}
#endif

TEST_LIST = {
  {"gk_geometry_surf_io_z_cut_ho", test_gk_geometry_surf_io_z_cut_ho},
#ifdef GKYL_HAVE_CUDA
  {"gk_geometry_surf_io_z_cut_dev", test_gk_geometry_surf_io_z_cut_dev},
#endif
  {NULL, NULL}
};
