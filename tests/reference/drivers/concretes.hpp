#pragma once

// The concretes of the drivers concrete_material, layered_shell_section and layered_shell_element, made by OpenSees' own command
// `nDMaterial ASDConcrete3D`: "c30" (-fc 30, the laws the command makes, in MPa), "soft" (lists of strains, stresses and damages
// in MPa, -Kc, -cdf and -autoRegularization), "ductile" (no softening in compression; lists that OpenSees has to repair); and
// "wall", the one of the layered sections (layered_sections.hpp; kN and m).
// Their line in the file headers: E nu rho Kc cdf fc lch_ref (0: the laws are not fitted to the element), then the numbers of
// tension and compression points (0: the laws made from fc) and the lists Te Ts Td Ce Cs Cd.

#include <ASDShellT3.h>
#include <NDMaterial.h>
#include <tcl.h>

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class Domain;
void* OPS_ASDConcrete3DMaterial(void);
extern "C" int OPS_ResetInputNoBuilder(ClientData clientData, Tcl_Interp* interp, int cArg, int mArg, const char** argv,
                                       Domain* domain);

namespace {

struct Concrete {
  std::string name;
  double E, nu, rho, Kc, cdf, fc, lch_ref;
  std::array<std::vector<double>, 6> lists;  // Te Ts Td Ce Cs Cd

  // tag: one of its own for each concrete. OpenSees keeps the first laws of every tag for the whole process and fits a later
  // material with that tag from them (docs/deviations.md, "PlasticDamageConcrete").
  NDMaterial* make(int tag) const {
    std::vector<std::string> args = {"nDMaterial", "ASDConcrete3D", std::to_string(tag), text(E), text(nu),
                                     "-rho", text(rho), "-Kc", text(Kc), "-cdf", text(cdf)};
    if (fc > 0.0) args.insert(args.end(), {"-fc", text(fc)});
    const char* flags[6] = {"-Te", "-Ts", "-Td", "-Ce", "-Cs", "-Cd"};
    for (std::size_t k = 0; k < 6; ++k)
      if (!lists[k].empty()) {
        args.emplace_back(flags[k]);
        for (const double v : lists[k]) args.push_back(text(v));
      }
    if (lch_ref > 0.0) args.insert(args.end(), {"-autoRegularization", text(lch_ref)});
    std::vector<const char*> argv;
    for (const auto& a : args) argv.push_back(a.c_str());
    Tcl_Interp* interp = Tcl_CreateInterp();
    OPS_ResetInputNoBuilder(nullptr, interp, 2, static_cast<int>(argv.size()), argv.data(), nullptr);
    auto* made = static_cast<NDMaterial*>(OPS_ASDConcrete3DMaterial());
    Tcl_DeleteInterp(interp);
    if (made == nullptr) throw std::runtime_error("OpenSees refused the concrete " + name);
    return made;
  }
  std::string line() const {
    std::string s = "concrete";
    for (const double v : {E, nu, rho, Kc, cdf, fc, lch_ref, static_cast<double>(lists[0].size()), static_cast<double>(lists[3].size())})
      s += " " + text(v);
    for (const auto& l : lists)
      for (const double v : l) s += " " + text(v);
    return s;
  }
  static std::string text(double v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
  }
};

const std::vector<Concrete>& concretes() {
  static const std::vector<Concrete> all = {
      {"c30", 3.0e4, 0.2, 2.4e-9, 2.0 / 3.0, 0.0, 30.0, 0.0, {}},
      {"soft",
       2.8e4,
       0.18,
       2.5e-9,
       0.7,
       0.6,
       0.0,
       100.0,
       {{{1.0e-4, 1.5e-4, 5.0e-4, 2.5e-3},
         {2.8, 3.0, 0.9, 0.03},
         {0.0, 0.05, 0.6, 0.97},
         {5.0e-4, 1.0e-3, 2.0e-3, 5.0e-3, 1.0e-2},
         {14.0, 22.0, 28.0, 14.0, 3.0},
         {0.0, 0.05, 0.2, 0.6, 0.9}}}},
      {"ductile",
       3.0e4,
       0.2,
       0.0,
       2.0 / 3.0,
       0.0,
       0.0,
       50.0,
       {{{0.0, 1.0e-4, 1.2e-4, 1.2e-4, 1.0e-3},
         {0.0, 2.9, 3.4, 3.4, 0.5},
         {0.0, 0.2, 0.1, 0.0, 0.8},
         {-4.0e-4, -1.0e-3, -3.0e-3},
         {-12.0, -45.0, -30.0},
         {0.0, 0.0, 0.0}}}}};
  return all;
}

const Concrete& wall_concrete() {
  static const Concrete c = {"wall",
                             3.0e7,
                             0.2,
                             2.4,
                             2.0 / 3.0,
                             0.0,
                             0.0,
                             0.2,
                             {{{1.0e-4, 1.5e-4, 6.0e-4, 3.0e-3},
                               {2.9e3, 3.0e3, 1.0e3, 30.0},
                               {0.0, 0.0, 0.5, 0.95},
                               {5.0e-4, 1.0e-3, 2.0e-3, 6.0e-3, 1.5e-2},
                               {1.5e4, 2.4e4, 3.0e4, 1.5e4, 4.0e3},
                               {0.0, 0.0, 0.1, 0.5, 0.85}}}};
  return c;
}

// An element that is there for its size only: a concrete asks the active element (ops_TheActiveElement) for it.
struct Sized : ASDShellT3 {
  double size = 0.0;
  double getCharacteristicLength() override { return size; }
};

}  // namespace
