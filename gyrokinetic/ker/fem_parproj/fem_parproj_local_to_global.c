#include <gkyl_fem_parproj_kernels.h>

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p1_inx_periodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = (long)parIdx;

    globalIdxs[1] = (long)parIdx+1L;



}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p2_inx_periodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;



}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p1_inx_nonperiodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = (long)parIdx;

    globalIdxs[1] = (long)parIdx+1L;



}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p2_inx_nonperiodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;



}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p1_upx_periodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = (long)parIdx;

    globalIdxs[1] = 0;


}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p2_upx_periodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 0;


}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p1_upx_nonperiodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = (long)parIdx;

    globalIdxs[1] = (long)parIdx+1L;


}

GKYL_CU_DH void fem_parproj_local_to_global_1x_ser_p2_upx_nonperiodicx(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;


}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p1_iny_periodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;


    globalIdxs[3] = 2L*(long)parIdx+3L;



}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p2_iny_periodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 5L*(long)parIdx;

    globalIdxs[1] = 5L*(long)parIdx+1L;

    globalIdxs[2] = 5L*(long)parIdx+2L;

    globalIdxs[3] = 5L*(long)parIdx+3L;

    globalIdxs[4] = 5L*(long)parIdx+4L;

    globalIdxs[5] = 5L*(long)parIdx+5L;


    globalIdxs[6] = 5L*(long)parIdx+6L;


    globalIdxs[7] = 5L*(long)parIdx+7L;



}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p1_iny_nonperiodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;


    globalIdxs[3] = 2L*(long)parIdx+3L;



}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p2_iny_nonperiodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 5L*(long)parIdx;

    globalIdxs[1] = 5L*(long)parIdx+1L;

    globalIdxs[2] = 5L*(long)parIdx+2L;

    globalIdxs[3] = 5L*(long)parIdx+3L;

    globalIdxs[4] = 5L*(long)parIdx+4L;

    globalIdxs[5] = 5L*(long)parIdx+5L;


    globalIdxs[6] = 5L*(long)parIdx+6L;


    globalIdxs[7] = 5L*(long)parIdx+7L;



}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p1_upy_periodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 0;

    globalIdxs[3] = 1;


}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p2_upy_periodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 5L*(long)parIdx;

    globalIdxs[1] = 5L*(long)parIdx+1L;

    globalIdxs[2] = 5L*(long)parIdx+2L;

    globalIdxs[3] = 5L*(long)parIdx+3L;

    globalIdxs[4] = 5L*(long)parIdx+4L;

    globalIdxs[5] = 0;

    globalIdxs[6] = 1;

    globalIdxs[7] = 2;


}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p1_upy_nonperiodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 2L*(long)parIdx;

    globalIdxs[1] = 2L*(long)parIdx+1L;

    globalIdxs[2] = 2L*(long)parIdx+2L;

    globalIdxs[3] = 2L*(long)parIdx+3L;


}

GKYL_CU_DH void fem_parproj_local_to_global_2x_ser_p2_upy_nonperiodicy(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 5L*(long)parIdx;

    globalIdxs[1] = 5L*(long)parIdx+1L;

    globalIdxs[2] = 5L*(long)parIdx+2L;

    globalIdxs[3] = 5L*(long)parIdx+3L;

    globalIdxs[4] = 5L*(long)parIdx+4L;

    globalIdxs[5] = 5L*(long)parIdx+5L;

    globalIdxs[6] = 5L*(long)parIdx+6L;

    globalIdxs[7] = 5L*(long)parIdx+7L;


}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p1_inz_periodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 4L*(long)parIdx;

    globalIdxs[1] = 4L*(long)parIdx+1L;

    globalIdxs[2] = 4L*(long)parIdx+2L;

    globalIdxs[3] = 4L*(long)parIdx+3L;

    globalIdxs[4] = 4L*(long)parIdx+4L;


    globalIdxs[5] = 4L*(long)parIdx+5L;


    globalIdxs[6] = 4L*(long)parIdx+6L;


    globalIdxs[7] = 4L*(long)parIdx+7L;



}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p2_inz_periodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 12L*(long)parIdx;

    globalIdxs[1] = 12L*(long)parIdx+1L;

    globalIdxs[2] = 12L*(long)parIdx+2L;

    globalIdxs[3] = 12L*(long)parIdx+3L;

    globalIdxs[4] = 12L*(long)parIdx+4L;

    globalIdxs[5] = 12L*(long)parIdx+5L;

    globalIdxs[6] = 12L*(long)parIdx+6L;

    globalIdxs[7] = 12L*(long)parIdx+7L;

    globalIdxs[8] = 12L*(long)parIdx+8L;

    globalIdxs[9] = 12L*(long)parIdx+9L;

    globalIdxs[10] = 12L*(long)parIdx+10L;

    globalIdxs[11] = 12L*(long)parIdx+11L;

    globalIdxs[12] = 12L*(long)parIdx+12L;


    globalIdxs[13] = 12L*(long)parIdx+13L;


    globalIdxs[14] = 12L*(long)parIdx+14L;


    globalIdxs[15] = 12L*(long)parIdx+15L;


    globalIdxs[16] = 12L*(long)parIdx+16L;


    globalIdxs[17] = 12L*(long)parIdx+17L;


    globalIdxs[18] = 12L*(long)parIdx+18L;


    globalIdxs[19] = 12L*(long)parIdx+19L;



}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p1_inz_nonperiodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 4L*(long)parIdx;

    globalIdxs[1] = 4L*(long)parIdx+1L;

    globalIdxs[2] = 4L*(long)parIdx+2L;

    globalIdxs[3] = 4L*(long)parIdx+3L;

    globalIdxs[4] = 4L*(long)parIdx+4L;


    globalIdxs[5] = 4L*(long)parIdx+5L;


    globalIdxs[6] = 4L*(long)parIdx+6L;


    globalIdxs[7] = 4L*(long)parIdx+7L;



}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p2_inz_nonperiodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 12L*(long)parIdx;

    globalIdxs[1] = 12L*(long)parIdx+1L;

    globalIdxs[2] = 12L*(long)parIdx+2L;

    globalIdxs[3] = 12L*(long)parIdx+3L;

    globalIdxs[4] = 12L*(long)parIdx+4L;

    globalIdxs[5] = 12L*(long)parIdx+5L;

    globalIdxs[6] = 12L*(long)parIdx+6L;

    globalIdxs[7] = 12L*(long)parIdx+7L;

    globalIdxs[8] = 12L*(long)parIdx+8L;

    globalIdxs[9] = 12L*(long)parIdx+9L;

    globalIdxs[10] = 12L*(long)parIdx+10L;

    globalIdxs[11] = 12L*(long)parIdx+11L;

    globalIdxs[12] = 12L*(long)parIdx+12L;


    globalIdxs[13] = 12L*(long)parIdx+13L;


    globalIdxs[14] = 12L*(long)parIdx+14L;


    globalIdxs[15] = 12L*(long)parIdx+15L;


    globalIdxs[16] = 12L*(long)parIdx+16L;


    globalIdxs[17] = 12L*(long)parIdx+17L;


    globalIdxs[18] = 12L*(long)parIdx+18L;


    globalIdxs[19] = 12L*(long)parIdx+19L;



}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p1_upz_periodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 4L*(long)parIdx;

    globalIdxs[1] = 4L*(long)parIdx+1L;

    globalIdxs[2] = 4L*(long)parIdx+2L;

    globalIdxs[3] = 4L*(long)parIdx+3L;

    globalIdxs[4] = 0;

    globalIdxs[5] = 1;

    globalIdxs[6] = 2;

    globalIdxs[7] = 3;


}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p2_upz_periodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 12L*(long)parIdx;

    globalIdxs[1] = 12L*(long)parIdx+1L;

    globalIdxs[2] = 12L*(long)parIdx+2L;

    globalIdxs[3] = 12L*(long)parIdx+3L;

    globalIdxs[4] = 12L*(long)parIdx+4L;

    globalIdxs[5] = 12L*(long)parIdx+5L;

    globalIdxs[6] = 12L*(long)parIdx+6L;

    globalIdxs[7] = 12L*(long)parIdx+7L;

    globalIdxs[8] = 12L*(long)parIdx+8L;

    globalIdxs[9] = 12L*(long)parIdx+9L;

    globalIdxs[10] = 12L*(long)parIdx+10L;

    globalIdxs[11] = 12L*(long)parIdx+11L;

    globalIdxs[12] = 0;

    globalIdxs[13] = 1;

    globalIdxs[14] = 2;

    globalIdxs[15] = 3;

    globalIdxs[16] = 4;

    globalIdxs[17] = 5;

    globalIdxs[18] = 6;

    globalIdxs[19] = 7;


}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p1_upz_nonperiodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 4L*(long)parIdx;

    globalIdxs[1] = 4L*(long)parIdx+1L;

    globalIdxs[2] = 4L*(long)parIdx+2L;

    globalIdxs[3] = 4L*(long)parIdx+3L;

    globalIdxs[4] = 4L*(long)parIdx+4L;

    globalIdxs[5] = 4L*(long)parIdx+5L;

    globalIdxs[6] = 4L*(long)parIdx+6L;

    globalIdxs[7] = 4L*(long)parIdx+7L;


}

GKYL_CU_DH void fem_parproj_local_to_global_3x_ser_p2_upz_nonperiodicz(int numCellsPar, int parIdx, long *globalIdxs)
{
  // numCellsPar: number of cells in parallel direction.
  // parIdx:     index of current cell in parallel direction.
  // globalIdxs: global linear index of each basis function/node in current cell.

    globalIdxs[0] = 12L*(long)parIdx;

    globalIdxs[1] = 12L*(long)parIdx+1L;

    globalIdxs[2] = 12L*(long)parIdx+2L;

    globalIdxs[3] = 12L*(long)parIdx+3L;

    globalIdxs[4] = 12L*(long)parIdx+4L;

    globalIdxs[5] = 12L*(long)parIdx+5L;

    globalIdxs[6] = 12L*(long)parIdx+6L;

    globalIdxs[7] = 12L*(long)parIdx+7L;

    globalIdxs[8] = 12L*(long)parIdx+8L;

    globalIdxs[9] = 12L*(long)parIdx+9L;

    globalIdxs[10] = 12L*(long)parIdx+10L;

    globalIdxs[11] = 12L*(long)parIdx+11L;

    globalIdxs[12] = 12L*(long)parIdx+12L;

    globalIdxs[13] = 12L*(long)parIdx+13L;

    globalIdxs[14] = 12L*(long)parIdx+14L;

    globalIdxs[15] = 12L*(long)parIdx+15L;

    globalIdxs[16] = 12L*(long)parIdx+16L;

    globalIdxs[17] = 12L*(long)parIdx+17L;

    globalIdxs[18] = 12L*(long)parIdx+18L;

    globalIdxs[19] = 12L*(long)parIdx+19L;


}

