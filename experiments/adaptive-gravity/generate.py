from pathlib import Path
import sys
root=Path(__file__).resolve().parent
s=(root.parents[1]/'src/exec/explicit_analysis.cpp').read_text()
t=(root/'trial.cpp').read_text()
helper=t[:t.index('void validate()')]+'''
static void settle(InternalForce& force,const compile::Compiled& c,GroundMotions& motion,ForceSettings fs,const io::Model& model){
 auto u=force.u;
 int n=force.num_equations();
 bool use=true;
'''+t[t.index(' if(!model.plain_patterns.empty())'):t.index(' double lambda=')]+'''
 std::ifstream file("hybrid-elastic.bin",std::ios::binary);
 file.read(reinterpret_cast<char*>(u.data()),sizeof(double)*n);
 if(!file || file.peek()!=EOF)throw std::runtime_error("snapshot shape mismatch");
 auto evaluate=[&]()->Array{
    force.compute(fs);
    if(force.failed_element()>=0)throw std::runtime_error("element failure");
    motion.apply_drm(1.,force.f);
    return -Eigen::Map<Array>(force.f.data(),n);
 };
 double peak=evaluate().cwiseAbs().maxCoeff();
 printf("Elastic residual %.12g\\n",peak);
 if(!std::isfinite(peak)||peak>0.322771288)throw std::runtime_error("elastic replay mismatch");
 force.commit_state();
 force.expand_displacement(u);
 for(size_t i=0;i<model.materials.size();++i)if(io::has_material_stage(model.materials[i]))force.set_material_stage(i,1);
 force.step=StepContext{1.,0.,0};
 double ref=evaluate().cwiseAbs().maxCoeff();
 if(!std::isfinite(ref) || ref<=0)throw std::runtime_error("plastic reference mismatch");
 if(!integrate(force,u,os,s,ref*1e-5,evaluate))throw std::runtime_error("plastic equilibrium failed");
 force.expand_displacement(u);
 for(int i=0;i<d.num_nodes();i++)if(d.ndf[i]==6 && c.coords[i+2*d.num_nodes()]>=5.599)
   printf("settled head %lld %.12g mm\\n",(long long)d.node_tag[i],-1000*u(d.equation(i,2)));
}
'''
s=s[:s.index('    run_implicit(io::gravity_balance')]+'''
    if(switched.empty())run_implicit(io::gravity_balance(g,name,1.));
    else{
      double begin=now();
      settle(force,c,motions,choice.settings,model);
      printf("bent gravity %.4f s\\n",now()-begin);
      for(auto i:switched)material_stage[i]=1;
      Kokkos::deep_copy(v_elem,0.);
      Kokkos::deep_copy(v_rec,0.);
      Kokkos::deep_copy(a,0.);
      time=1.;
    }
'''+s[s.index('    motions.load_const(time);',s.index('    run_implicit(io::gravity_balance')):]
s=s.replace('    double dt = an->dt;', '''    printf("start dynamic dt %.10g planned %d steps\\n",an->dt,an->num_steps.value_or(0));
    double dt = an->dt;''').replace('      if (opt.nan_check_interval > 0 && k % opt.nan_check_interval == 0 && !finite()', '''      if(k%1000==0)printf("dynamic %lld time %.9g elapsed %.4g s\\n",(long long)k,time,now()-t0);
      if (opt.nan_check_interval > 0 && k % opt.nan_check_interval == 0 && !finite()''')
Path(sys.argv[1]).write_text(helper+s+'''
int main(int argc,char** argv){
 setvbuf(stdout,nullptr,_IOLBF,0);
 Runtime rt(argc,argv);
 auto model=io::read_model("model.femorax.h5");
 if(argc>1)std::get<io::DynamicStep>(model.process.back().step).final_time=std::stod(argv[1]);
 auto report=run_model(model,RunOptions{});
 printf("records %lld\\n",(long long)report.records);
}
''')
