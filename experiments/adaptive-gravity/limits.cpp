#include "exec/implicit_stage.hpp"
#include "exec/matrix_free_operator.hpp"
#include "exec/force_settings.hpp"
#include "exec/runtime.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "solvers/chebyshev.hpp"
#include "io/purpose_stages.hpp"
#include "io/model_reader.hpp"
#include <cmath>
#include <numbers>
#include <cstdio>
#include <fstream>
using namespace femorax;
using namespace femorax::exec;
int main(int argc,char** argv){
 Runtime rt(argc,argv);
 auto model=io::read_model("model.femorax.h5");
 compile::add_embedded_beam_interfaces(model);
 compile::CompileOptions co;
 co.simd_width=simd_width();
 auto c=compile::compile_model(model,co);
 InternalForce f(c,GeometryCache::Auto);
 auto active=compile::batch_activity_after(c,c.batch_active,0);
 compile::assemble_masses(model,c,active,{});
 f.set_batch_activity(active); f.set_row_activity(c.slot_active); f.refresh_masses(c);f.set_equation_activity(c.equation_active);
 auto dt=f.element_critical_dts(ExplicitScheme::ExplicitDifference);
 for(size_t i=0;i<dt.size();++i){
 auto &v=dt[i];auto &b=c.batches[i];
 auto it=std::min_element(v.begin(),v.end());
 printf("batch %zu count %zu tag %lld min %.12g max %.12g\n",i,v.size(),(long long)b.tag[it-v.begin()],*it,*std::max_element(v.begin(),v.end()));
 }
 printf("fixed %.12g\n",f.min_critical_dt(ExplicitScheme::ExplicitDifference,InternalForce::Batches::Fixed));
}
