#include <gkyl_fem_parproj_kernels.h>

long fem_parproj_num_nodes_global_1x_ser_p1_periodicx(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return (long)numCellsPar;
}

long fem_parproj_num_nodes_global_1x_ser_p2_periodicx(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 2L*((long)numCellsPar-1L)+2L;
}

long fem_parproj_num_nodes_global_1x_ser_p1_nonperiodicx(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return (long)numCellsPar+1L;
}

long fem_parproj_num_nodes_global_1x_ser_p2_nonperiodicx(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 2L*((long)numCellsPar-1L)+3L;
}

long fem_parproj_num_nodes_global_2x_ser_p1_periodicy(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 2L*((long)numCellsPar-1L)+2L;
}

long fem_parproj_num_nodes_global_2x_ser_p2_periodicy(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 5L*((long)numCellsPar-1L)+5L;
}

long fem_parproj_num_nodes_global_2x_ser_p1_nonperiodicy(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 2L*((long)numCellsPar-1L)+4L;
}

long fem_parproj_num_nodes_global_2x_ser_p2_nonperiodicy(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 5L*((long)numCellsPar-1L)+8L;
}

long fem_parproj_num_nodes_global_3x_ser_p1_periodicz(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 4L*((long)numCellsPar-1L)+4L;
}

long fem_parproj_num_nodes_global_3x_ser_p2_periodicz(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 12L*((long)numCellsPar-1L)+12L;
}

long fem_parproj_num_nodes_global_3x_ser_p1_nonperiodicz(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 4L*((long)numCellsPar-1L)+8L;
}

long fem_parproj_num_nodes_global_3x_ser_p2_nonperiodicz(int numCellsPar)
{
  // numCellsPar:  number of cells in parallel direction.

  return 12L*((long)numCellsPar-1L)+20L;
}

