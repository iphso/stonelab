// Checks a .vdb written by cinema/vdb.ts against the OpenVDB library: the grid opens, every voxel
// of its box equals the dense field it came from, bitwise (a vec3s grid: channels channel..+2),
// and the transform puts voxel (0,0,0) at the grid corner plus half a cell. dense.f32 "-" skips the
// value check. A level set also gets OpenVDB's checkLevelSet and is meshed (volumeToMesh). Not part of the vitest run (needs OpenVDB):
//
//   c++ -std=c++17 -O2 vdb-check.cpp -I/opt/homebrew/include -L/opt/homebrew/lib -lopenvdb -ltbb -o vdb-check
//   vdb-check <file.vdb> <grid> <dense.f32> nx ny nz stride channel dx ox oy oz
//
// dense.f32: the field's floats, cell (i + nx*(j + ny*k)), `stride` per cell (cache-vdb's --dense).
#include <openvdb/openvdb.h>
#include <openvdb/tools/Diagnostics.h>
#include <openvdb/tools/VolumeToMesh.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 13) { std::fprintf(stderr, "usage: vdb-check file.vdb grid dense.f32 nx ny nz stride channel dx ox oy oz\n"); return 2; }
  openvdb::initialize();
  const int nx = std::atoi(argv[4]), ny = std::atoi(argv[5]), nz = std::atoi(argv[6]), stride = std::atoi(argv[7]), ch = std::atoi(argv[8]);
  const double dx = std::atof(argv[9]), o[3] = {std::atof(argv[10]), std::atof(argv[11]), std::atof(argv[12])};
  const bool compare = std::strcmp(argv[3], "-") != 0;
  std::vector<float> dense(compare ? size_t(nx) * ny * nz * stride : 0);
  if (compare) {
    std::ifstream in(argv[3], std::ios::binary);
    in.read(reinterpret_cast<char*>(dense.data()), dense.size() * sizeof(float));
    if (!in) { std::fprintf(stderr, "short dense file\n"); return 2; }
  }

  openvdb::io::File file(argv[1]);
  file.open();
  openvdb::GridBase::Ptr base = file.readGrid(argv[2]);
  file.close();
  size_t bad = 0, active = 0;
  auto same = [](float x, float y) { uint32_t a, b; std::memcpy(&a, &x, 4); std::memcpy(&b, &y, 4); return a == b; };
  auto check = [&](auto grid, int n, auto component) {
    auto acc = grid->getConstAccessor();
    for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      const openvdb::Coord c(i, j, k);
      const auto got = acc.getValue(c);
      if (acc.isValueOn(c)) active++;
      for (int q = 0; compare && q < n; q++) {
        const float want = dense[(size_t(i) + size_t(nx) * (j + size_t(ny) * k)) * stride + ch + q];
        if (!same(component(got, q), want) && bad++ < 5) std::fprintf(stderr, "  (%d,%d,%d)[%d]: vdb %g, cache %g\n", i, j, k, q, component(got, q), want);
      }
    }
  };
  if (auto g = openvdb::gridPtrCast<openvdb::FloatGrid>(base)) check(g, 1, [](float v, int) { return v; });
  else if (auto g = openvdb::gridPtrCast<openvdb::Vec3SGrid>(base)) check(g, 3, [](const openvdb::Vec3s& v, int q) { return v[q]; });
  else { std::fprintf(stderr, "no float or vec3s grid %s\n", argv[2]); return 1; }
  auto grid = base;
  bool levelSetOk = true;
  if (auto ls = openvdb::gridPtrCast<openvdb::FloatGrid>(base); ls && ls->getGridClass() == openvdb::GRID_LEVEL_SET) {
    const std::string why = openvdb::tools::checkLevelSet(*ls);
    std::vector<openvdb::Vec3s> points;
    std::vector<openvdb::Vec4I> quads;
    openvdb::tools::volumeToMesh(*ls, points, quads, 0.0);
    openvdb::Vec3s lo(1e30f), hi(-1e30f);
    for (auto& p : points) for (int q = 0; q < 3; q++) { lo[q] = std::min(lo[q], p[q]); hi[q] = std::max(hi[q], p[q]); }
    std::printf("  level set: %s; mesh %zu points, %zu quads, box (%.2f %.2f %.2f)-(%.2f %.2f %.2f) m\n", why.empty() ? "valid" : why.c_str(),
                points.size(), quads.size(), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
    levelSetOk = why.empty() && !quads.empty();
  }
  const openvdb::Vec3d w = grid->transform().indexToWorld(openvdb::Vec3d(0, 0, 0));
  const bool placed = std::fabs(w.x() - (o[0] + dx / 2)) < 1e-9 && std::fabs(w.y() - (o[1] + dx / 2)) < 1e-9 && std::fabs(w.z() - (o[2] + dx / 2)) < 1e-9 && std::fabs(grid->voxelSize().x() - dx) < 1e-12;
  std::printf("%s (%s): %zu values differ, %d voxels; %zu active, %zu leaves; placed %s; class %s\n",
              argv[2], grid->valueType().c_str(), bad, nx * ny * nz, active, size_t(grid->baseTree().leafCount()), placed ? "yes" : "NO",
              openvdb::GridBase::gridClassToString(grid->getGridClass()).c_str());
  return bad == 0 && placed && levelSetOk ? 0 : 1;
}
