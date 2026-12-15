#pragma once
#include "physics/elements/std_brick.hpp"
#include "physics/materials/pressure_depend_multi_yield.hpp"
#include <numbers>

// Specific to the initially stress-free, active-from-start, small-strain soil
// bricks in this pilot. Reconstruct the elastic mean stress from displacement.
inline double transition_bound(const compile::Batch& batch, size_t e,
    const compile::Compiled& c, const Vec& u, const io::NDMaterial& material) {
  using Brick = StdBrick<PressureDependMultiYield<20>>;
  const auto* p=std::get_if<io::PressureDependMultiYieldData>(&material.data);
  if (!p || batch.element!=io::ElementType::StdBrick || p->noYieldSurf<=0 ||
      p->frictionAng<=0 || p->pressDependCoe<0 || p->refPress<=0)
    throw std::runtime_error("unsupported material for confinement check");
  double xe[8][3], ue[8][3], xl[3][8];
  for(int a=0;a<8;++a){
    int node=batch.node.at(a*batch.padded+e);
    for(int j=0;j<3;++j){
      xe[a][j]=c.coords.at(node+j*c.dofs.num_nodes());
      int q=c.dofs.equation(node,j);
      ue[a][j]=q<0?0.:u(q);
    }
  }
  Brick::local_coords(xe,xl);
  const double sine=std::sin(p->frictionAng*std::numbers::pi/180.);
  const double residual=std::max(.0001*p->pa,2*p->c*(3.-sine)/(6.*sine));
  double bound=1.;
  bool tensile=false;
  for(int g=0;g<8;++g){
    Brick::PointShape shape;
    Brick::point_geometry(xl,g,shape);
    double trace=0.;
    for(int a=0;a<8;++a)for(int j=0;j<3;++j)trace+=shape.shp[j][a]*ue[a][j];
    const double mean=p->refBulkModul*trace;
    if(!std::isfinite(mean))throw std::runtime_error("invalid mean stress");
    tensile |= mean>residual;
    // The material caps tensile mean stress at zero on entry to plasticity.
    // Only the estimator uses this reconstruction. No material state is written.
    const double ratio=(residual-std::min(mean,0.))/(residual+p->refPress);
    bound=std::max(bound,std::pow(ratio,p->pressDependCoe));
  }
  if(!tensile)throw std::runtime_error("unexplained infinite step");
  return bound;
}
