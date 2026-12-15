#include <chrono>
#include "stability.hpp"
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
#include "block.hpp"
#include "pressure.hpp"
#include "hybrid.hpp"
#include "integrate.hpp"
void validate(){
 const int n=6;
 Matrix K=Matrix::Zero(n,n);
 Array target(n);target<<1,2,3,4,5,6;
 for(int i=0;i<n;i++){K(i,i)+=1;if(i){K(i-1,i-1)+=1;K(i-1,i)=K(i,i-1)=-1;}}
 auto apply=[&](const Array& x,Array& y){y=K*x;};
 for(auto rows:std::vector<std::vector<std::vector<int>>>{{},{{0,1,2},{3,4,5}}}){
  Scaling s(K.diagonal(),rows,apply);
  double scale=s.estimate(apply)*.45;
  Array u=Array::Zero(n),v=u,p=u;p[n-1]=1;
  for(int k=0;k<100000;k++){
   Array r=p-K*u;
   if(r.norm()<1e-10)break;
   s.advance(v,r,scale);u+=s.transform(v,true);
  }
  printf("spring chain max error %.4g\n",(u-target).lpNorm<Eigen::Infinity>());
  if(!u.allFinite()||(u-target).norm()>1.e-7)throw std::runtime_error("chain mismatch");
 }
}
int main(int argc,char** argv){
 setvbuf(stdout,nullptr,_IOLBF,0);
 Runtime rt(argc,argv);
 validate(); if(argc<3)return 0; const bool early=argc>3 && std::string(argv[3])=="early";
 const bool late=argc>3 && std::string(argv[3])=="late";
 const double tol=argc>4?std::stod(argv[4]):1.e-5;
 const int use=std::stoi(argv[1]),limit=std::stoi(argv[2]);
 auto model=io::read_model("model.femorax.h5");
 compile::add_embedded_beam_interfaces(model);
 compile::CompileOptions co;
 co.simd_width=simd_width();
 auto c=compile::compile_model(model,co);
 InternalForce force(c,GeometryCache::Auto);
 auto fs=choose_force_settings(force,c).settings;
 const int n=c.dofs.num_equations;
 auto u=force.u;
 Kokkos::deep_copy(u,0.);
 GroundMotions motion(model);
 motion.set_plain_loads(model,c.plain_loads);
 motion.set_load_slots(c.load_slot_pattern);
 Recorders rec(model,c); rec.attach(force);
 double massFactor=1.;
 auto plastic=[&](){
   const auto before=force.element_critical_dts(ExplicitScheme::ExplicitDifference);
   int count=0;
   std::vector<bool> changed(model.materials.size());
   for(size_t i=0;i<model.materials.size();++i)
     if(io::has_material_stage(model.materials[i])){
       changed[i]=force.set_material_stage(static_cast<int>(i),1);
       count+=changed[i];
     }
   if(!count)throw std::runtime_error("no soil switched");
   const auto after=force.element_critical_dts(ExplicitScheme::ExplicitDifference);
   // Same elements, geometry and mass. The change in critical step estimates
   // the stiffness increase from committed confinement at the stage transition.
   for(size_t j=0;j<after.size();++j){
     if(!force.batch_active(j))continue;
     const auto& batch=c.batches.at(j);
     size_t selected=0,invalid=0,invalidChanged=0,recovered=0;
     for(size_t i=0;i<after[j].size();++i){
       const auto mat=batch.params.at(batch.param.at(i)).material;
       if(!changed.at(mat)){
         const double ratio=before[j][i]/after[j][i];
         if(!std::isfinite(ratio) || ratio<=0){
           if(!invalid)printf("excluded unchanged material at tag %lld, steps %.9g, %.9g\n",
                              (long long)batch.tag.at(i),before[j][i],after[j][i]);
           ++invalid;
         }
         continue;
       }
       ++selected;
       if(after[j][i]==INFINITY && std::isfinite(before[j][i]) && before[j][i]>0 && late){
         const double bound=transition_bound(batch,i,c,u,model.materials.at(mat));
         printf("tensile element %lld point bound %.9g\n",(long long)batch.tag.at(i),bound);
         massFactor=std::max(massFactor,bound);
         ++recovered;
         continue;
       }
       try {massFactor=update_mass_factor(massFactor,before.at(j).at(i),after[j][i]);}
       catch(const std::runtime_error&){
         if(invalidChanged++<10)fprintf(stderr,"invalid tag %lld before %.12g after %.12g\n",
                    (long long)batch.tag[i],before[j][i],after[j][i]);
       }
     }
     if(recovered)printf("verified tensile elements %zu\n",recovered);
     if(invalidChanged){fprintf(stderr,"invalid estimates %zu\n",invalidChanged);std::exit(8);}
     printf("batch %zu selected %zu of %zu, invalid ratios on unchanged %zu\n",j,selected,after[j].size(),invalid);
   }
   printf("automatic pseudo mass factor %.9g\n",massFactor);
   printf("plastic stage, %d material(s)\n",count);
 };
 {
 Vec v("v",n),a("a",n);
 ImplicitStage soil(force,c,u,v,a,fs);
 double time=0.;
 soil.run(io::gravity_balance(std::get<io::GravityStep>(model.process[0].step),"Soil",1.),time,motion,rec,true);
 if(early){
  plastic();
  soil.run(io::gravity_balance(std::get<io::GravityStep>(model.process[0].step),"Plastic soil",0.),time,motion,rec,true);
 }
 motion.load_const(time);
 }
 auto active=compile::batch_activity_after(c,c.batch_active,0);
 compile::assemble_masses(model,c,active,{});
 force.set_batch_activity(active);
 force.set_row_activity(c.slot_active);
 force.refresh_masses(c);
 force.set_equation_activity(c.equation_active);
 if(!model.plain_patterns.empty())motion.activate(model.plain_patterns.at(0).tag);
 force.step=StepContext{1.,1.,0};
 motion.load_factors(1.,force.step);
 motion.evaluate(1.);
 auto os=force.resolve(OperatorSettings{});
 if(os.tangent==TangentSource::Stored){force.enable_stored_tangents();force.store_tangents(u,os);}
 MatrixFreeOperator op(force,u,OperatorCoefficients{1.,0.,0.,true},os);
 solvers::ChebyshevOptions opts;
 opts.power_iterations=50;opts.safety=1.25;
 solvers::Chebyshev est(opts,simd_width());est.setup(op);
 Vec diag("diag",n),v("pseudo",n);
 op.diagonal(diag);
 Vec in("probe",n),out("product",n);
 auto multiply=[&](const Array& x,Array& y){
  Eigen::Map<Array>(in.data(),n)=x;
  op.apply(in,out);
  y=Eigen::Map<Array>(out.data(),n);
 };
 std::vector<std::vector<int>> rows;
 auto& d=c.dofs;
 if(use)for(int i=0;i<d.num_constrained();++i)
   rows.emplace_back(d.con_eq.begin()+d.con_start[i],d.con_eq.begin()+d.con_start[i+1]);
 Scaling s(Eigen::Map<Array>(diag.data(),n),rows,multiply);
 double lambda=use?s.estimate(multiply):est.lambda_max();
 if(argc>5)throw std::invalid_argument("no manual multiplier");
 printf("initial %.6g with scaling %.6g\n",est.lambda_max(),lambda);
 Array vel=Array::Zero(n);
 double ref=0;
 for(int pass=0;pass<=(late?1:0);++pass){
 if(pass){plastic();vel.setZero();force.step=StepContext{1.,0.,0};}
 bool converged=false;
 const bool replay=late && !pass && std::getenv("REPLAY_ELASTIC");
 for(int k=0;k<=limit;k++){
  force.compute(fs);
  if(force.failed_element()>=0)return 4;
  motion.apply_drm(1.,force.f);
  Array r=-Eigen::Map<Array>(force.f.data(),n);
  if(!r.allFinite())return 5;
  if((k%10==0) || ((pass || early) && k<100)){
   double peak=r.lpNorm<Eigen::Infinity>();
   if(!k)ref=std::max(peak,ref);
   if((pass || early) && k<100) {printf("trial %d peak %.9g\n",k,peak);fflush(stdout);}
   if(k%250==0 || ((pass || early) && k%50==0) || peak<=tol*ref){
     if(pass && k%250==0){
       Eigen::Index worst;
       r.cwiseAbs().maxCoeff(&worst);
       printf("peak equation %lld\n",(long long)worst);
     }
     printf("step %d max %.9g ratio %.9g\n",k,peak,peak/ref);fflush(stdout);
   }
   if(k%10==0 && peak<=tol*ref){converged=true;break;}
  }
  if(replay && k==0){
    std::ifstream file("hybrid-elastic.bin",std::ios::binary);
    file.read(reinterpret_cast<char*>(u.data()),sizeof(double)*n);
    if(!file || file.peek()!=EOF)throw std::runtime_error("snapshot shape mismatch");
    continue;
  }
  if(replay){
    double peak=r.lpNorm<Eigen::Infinity>();
    printf("Re-evaluated snapshot residual %.12g N\n",peak);
    if(!std::isfinite(peak) || peak>tol*ref)return 7;
    converged=true;
    break;
  }
  if(pass || k==limit){
    printf("handoff at %d peak %.10g reference %.10g\n",k,r.lpNorm<Eigen::Infinity>(),ref);
    vel.setZero();
    auto evaluate=[&]()->Array{
      force.compute(fs);
      if(force.failed_element()>=0)throw std::runtime_error("element update failed");
      motion.apply_drm(1.,force.f);
      return -Eigen::Map<Array>(force.f.data(),n);
    };
    if(pass){
      std::vector<io::Tag> tags;
      for(const auto& batch:c.batches)for(int i=0;i<batch.count;++i)
        if(io::has_material_stage(model.materials.at(batch.params.at(batch.param.at(i)).material)))
          tags.push_back(batch.tag.at(i));
      int sel=force.select_elements(tags);
      auto start=std::chrono::steady_clock::now();
      bool ok=integrate(force,u,os,s,ref*tol,evaluate);
      printf("seconds %.6f converged %d\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),ok);
      if(!ok)return 2;
      force.expand_displacement(u);
      for(int i=0;i<d.num_nodes();i++)if(d.ndf[i]==6 && c.coords[i+2*d.num_nodes()]>=5.599)
        printf("final head %lld settlement_mm %.12g\n",(long long)d.node_tag[i],-1000*u(d.equation(i,2)));
      Vec stress("stress",tags.size()*6);
      force.element_output(sel,0,stress,0);
      Kokkos::fence();
      std::ofstream file(std::string(getenv("CASE"))+".bin",std::ios::binary);
      file.write(reinterpret_cast<char*>(stress.data()),sizeof(double)*tags.size()*6);
      printf("soil elements %zu stress norm %.9g\n",tags.size(),Eigen::Map<Array>(stress.data(),tags.size()*6).norm());
      return file?0:3;
    }
    converged=finish_balance(force,u,os,s,r,ref,tol,evaluate);
    if(converged){
      const double peak=evaluate().lpNorm<Eigen::Infinity>();
      printf("recheck %.12g N ratio %.12g\n",peak,peak/ref);
      converged=std::isfinite(peak) && peak<=tol*ref;
    }
    break;
  }
  if(r.lpNorm<Eigen::Infinity>()>1e4*ref){puts("Diagnostic growth threshold exceeded");return 6;}
  s.advance(vel,r,.45*lambda*massFactor);
  Eigen::Map<Array>(u.data(),n)+=s.transform(vel,true);
 }

 if(!converged){puts("Unconverged stage");return 2;}
 if(late && !pass && !replay){
   std::ofstream snapshot("hybrid-elastic.bin",std::ios::binary);
   snapshot.write(reinterpret_cast<const char*>(u.data()),sizeof(double)*n);
   if(!snapshot)throw std::runtime_error("snapshot write");
 }
 force.commit_state();
 if(!pass && std::getenv("ELASTIC_ONLY"))return 0;
 force.expand_displacement(u);
 for(int i=0;i<d.num_nodes();i++){
   if(d.ndf[i]!=6 || c.coords[i+2*d.num_nodes()]<5.599)continue;
   printf("head tag %lld z displacement %.12g m\n",(long long)d.node_tag[i],u(d.equation(i,2)));
 }
 fflush(stdout);
 }
}
