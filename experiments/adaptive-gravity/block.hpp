#include <Eigen/Dense>
#include <map>
#include <numeric>
#include <random>
using Matrix=Eigen::MatrixXd;
using Array=Eigen::VectorXd;
struct Patch {
 std::vector<int> ids;
 Matrix L;
};
struct Scaling {
 Array d;
 std::vector<Patch> patches;
 template<class Apply>
 Scaling(const Array& diagonal, const std::vector<std::vector<int>>& rows, Apply apply):d(diagonal.cwiseSqrt()){
   const int n=d.size();
   if(!(d.minCoeff()>0) || !d.allFinite())throw std::runtime_error("bad diagonal");
   std::vector<int> parent(n);std::iota(parent.begin(),parent.end(),0);
   auto root=[&](int i){while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
   for(const auto& row:rows)for(int i:row)parent[root(i)]=root(row.front());
   std::map<int,std::vector<int>> groups;
   for(const auto& row:rows)for(int i:row)groups[root(i)].push_back(i);
   Array e=Array::Zero(n),y(n);
   size_t bytes=0;
   for(auto& [key,ids]:groups){
     (void)key;
     std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
     int m=ids.size();if(m<2)continue;
     if(m>512){printf("diagonal fallback %d\n",m);continue;}
     Matrix a(m,m);
     for(int j=0;j<m;j++){
       e[ids[j]]=1;apply(e,y);e[ids[j]]=0;
       for(int i=0;i<m;i++)a(i,j)=y[ids[i]];
     }
     double asym=(a-a.transpose()).norm()/a.norm();
     if(asym>1e-8 || !a.allFinite())throw std::runtime_error("invalid block");
     Eigen::LLT<Matrix> factor(a);
     if(factor.info()!=Eigen::Success){printf("nonpositive block %d skipped\n",m);continue;}
     patches.push_back({ids,factor.matrixL()});
     bytes+=m*m*sizeof(double);
     printf("block %d asymmetry %.3g\n",m,asym);fflush(stdout);
   }
   printf("factor bytes %zu\n",bytes);
 }
 Array transform(const Array& x,bool transpose)const{
   Array y=x.cwiseQuotient(d);
   for(const auto& b:patches){
     Array z=x(b.ids);
     if(transpose)b.L.transpose().triangularView<Eigen::Upper>().solveInPlace(z);
     else b.L.triangularView<Eigen::Lower>().solveInPlace(z);
     y(b.ids)=z;
   }
   return y;
 }
 template<class Apply> double estimate(Apply apply) const {
   std::mt19937 rng(1);std::normal_distribution<double> gaussian;
   Array x=Array::NullaryExpr(d.size(),[&](){return gaussian(rng);}),y(d.size());
   for(int k=0;k<50;k++){
     x.normalize();apply(transform(x,true),y);x=transform(y,false);
   }
   return 1.25*x.norm();
 }
 void advance(Array& velocity,const Array& r,double scale)const{
   const Array f=transform(r,false);
   velocity.array()+=(f.array()-.8*f.array().abs()*velocity.array().sign())/scale;
 }
};
