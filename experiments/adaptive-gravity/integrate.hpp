// Add the fixed reference stiffness product to the effective tangent.
struct Effective : solvers::LinearOperator {
 MatrixFreeOperator base,ref;
 Vec tmp;
 double weight=0;
 Effective(InternalForce& f,Vec u,OperatorCoefficients coeff,OperatorSettings os)
   :base(f,u,coeff,os),ref(f,u,{1.,0.,0.,true},os),tmp("reference",f.num_equations()){}
 const solvers::OperatorInfo& info()const override{return base.info();}
 void add(const solvers::Vector& y)const{
   Eigen::Map<Array>(y.data(),tmp.extent(0))+=weight*Eigen::Map<Array>(tmp.data(),tmp.extent(0));
 }
 void apply(const solvers::ConstVector& x,const solvers::Vector& y)const override{
   base.apply(x,y);
   if(weight){ref.apply(x,tmp);add(y);}
 }
 void diagonal(const solvers::Vector& y)const override{
   base.diagonal(y);
   if(weight){ref.diagonal(tmp);add(y);}
 }
};
template<class Eval>
bool integrate(InternalForce& force, Vec u,OperatorSettings os,Scaling& blocks,double target,Eval eval){
 const int n=force.num_equations();
 Eigen::Map<Array> x(u.data(),n);
 double h=std::stod(getenv("DT")),alpha=std::stod(getenv("ALPHA")),gamma=std::stod(getenv("GAMMA")),beta=.25*(gamma+.5)*(gamma+.5);
 printf("gamma %g beta %g\n",gamma,beta);
 double t=0;
 const double bK=std::stod(getenv("BK"));
 printf("initial stiffness damping %.9g s\n",bK);
 if(getenv("AUTO_EST")){
   Vec dk("k0",n),dm("mass",n);
   force.operator_diagonal({1.,0.,0.,true},os,u,dk);
   force.operator_diagonal({0.,0.,1.,false},os,u,dm);
   std::vector<double> w;
   for(int i=0;i<n;i++)if(dk(i)>0 && dm(i)>0)w.push_back(std::sqrt(dk(i)/dm(i)));
   std::sort(w.begin(),w.end());
   double median=w.at(w.size()/2);
   alpha=2*median;h=std::min(.01,1/median);
   printf("median local frequency %g rad/s\n",median);
 }
 const double m=(1+alpha*gamma*h)/(beta*h*h);
 Effective op(force,u,{1.,0.,m,false},os);
 BlockInverse inv(blocks);
 Vec b("b",n),du("du",n),z("z",n),mz("mz",n);
 Array v=Array::Zero(n),a=v;
 int count=0;
 printf("dt %g alpha %g target %g\n",h,alpha,target);
 for(int j=1;j<=std::stoi(getenv("STEPS"));++j){
   const Array x0=x,v0=v,a0=a;
   op.weight=bK*gamma/(beta*h);
   op.base.set_coefficients({1.,0.,(1+alpha*gamma*h)/(beta*h*h),false});
   const Array xp=x+h*v+h*h*(.5-beta)*a,vp=v+h*(1-gamma)*a;
   x=xp;
   for(int k=0;k<=20;k++){
     a=(x-xp)/(beta*h*h); v=vp+gamma*h*a;
     Array r=eval();
     Eigen::Map<Array>(z.data(),n)=a+alpha*v;
     force.apply_operator({0.,0.,1.},os,u,z,mz);
     Array rhs=r-Eigen::Map<Array>(mz.data(),n);
     if(bK){
       Eigen::Map<Array>(z.data(),n)=v;
       op.ref.apply(z,mz);
       rhs-=bK*Eigen::Map<Array>(mz.data(),n);
     }
     double peak=rhs.cwiseAbs().maxCoeff();
     if(!rhs.allFinite())return false;
     if(peak<target*.1){
       t+=h;
       printf("time %.10g dt %.10g ",t,h);
       printf("step %d corrections %d gmres %d dyn %.6g static %.8g vmax %.6g amax %.6g\n",j,k,count,peak,r.cwiseAbs().maxCoeff(),v.cwiseAbs().maxCoeff(),a.cwiseAbs().maxCoeff());
       force.commit_state();
       if(r.cwiseAbs().maxCoeff()<target && v.norm()<1e-6 && a.norm()<1e-4)return true;
       if(k<=6)h=std::min((j>=50 && getenv("LONG_RUN"))?.1:.01,1.5*h);
       break;
     }
     if(k==20){
       x=x0;v=v0;a=a0;
       printf("rollback step %d time %.10g dt %.10g dynamic %.9g\n",j,t,h,peak);
       h*=.5;
       if(h<1e-6)return false;
       --j;
       break;
     }
     if(os.tangent==TangentSource::Stored)force.store_tangents(u,os);
     solvers::SolveOptions opts;opts.max_iterations=500;opts.relative_tolerance=.003;
     solvers::KrylovSolver solver(opts,simd_width(),60);solver.setup(op,&inv);
     Eigen::Map<Array>(b.data(),n)=rhs;
     Kokkos::deep_copy(du,0.);
     auto result=solver.solve(b,du);count+=result.iterations;
     printf("attempt %d %d imbalance %.7g iterations %d\n",j,k,peak,result.iterations);
     x+=Eigen::Map<Array>(du.data(),n);
   }
 }
 return false;
}
