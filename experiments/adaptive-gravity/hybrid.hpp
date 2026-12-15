#pragma once
#include "solvers/krylov.hpp"

// Single-process CPU prototype. Keep B = L L^T fixed, update Kt at each Newton step.
class BlockInverse final : public solvers::Preconditioner {
 public:
  explicit BlockInverse(const Scaling& blocks) : blocks_(blocks) {}
  std::string name() const override { return "constraint blocks"; }
  void setup(const solvers::LinearOperator& op) override {
    if (op.info().rows != blocks_.d.size()) throw std::runtime_error("operator size changed");
  }
  void apply(const solvers::ConstVector& r, const solvers::Vector& z) const override {
    const auto n = blocks_.d.size();
    const Array y = blocks_.transform(Eigen::Map<const Array>(r.data(), n), false);
    Eigen::Map<Array>(z.data(), n) = blocks_.transform(y, true);
  }
 private:
  const Scaling& blocks_;
};

template<class Evaluate>
bool finish_balance(InternalForce& force, const Vec& u, const OperatorSettings& os,
                    const Scaling& blocks, const Array& initial, double reference,
                    double tolerance, Evaluate evaluate) {
  const int n = static_cast<int>(initial.size());
  Eigen::Map<Array> displacement(u.data(), n);
  BlockInverse inverse(blocks);
  MatrixFreeOperator tangent(force, u, OperatorCoefficients{1.,0.,0.,false}, os);
  inverse.setup(tangent);
  Vec b("rhs", n), du("increment", n), product("Kt du", n);
  Array r = initial;
  int total = 0;
  for (int iteration=1; iteration<=40; ++iteration) {
    if (os.tangent == TangentSource::Stored) force.store_tangents(u, os);
    solvers::SolveOptions opt;
    opt.max_iterations=650;
    opt.relative_tolerance=0.03;
    solvers::KrylovSolver solver(opt,simd_width(),60);
    solver.setup(tangent,&inverse);
    Eigen::Map<Array>(b.data(),n)=r;
    Kokkos::deep_copy(du,0.);
    const auto result=solver.solve(b,du);
    total+=result.iterations;
    tangent.apply(du,product);
    const double linear=(r-Eigen::Map<Array>(product.data(),n)).norm()/r.norm();
    printf("Newton %d %s iterations %d total %d linear ratio %.7g\n",iteration,
           solver.name().c_str(),result.iterations,total,linear);
    fflush(stdout);
    if (!std::isfinite(linear) || linear>=1.) return false;
    const Array start=displacement;
    const Array direction=Eigen::Map<Array>(du.data(),n);
    const double norm=r.norm();
    // Compare the predicted force change with small actual trial perturbations.
    if (std::getenv("CHECK_DIRECTION")) {
      const Array predicted=Eigen::Map<Array>(product.data(),n);
      for (double h : {1.e-3,1.e-5,1.e-7}) {
        displacement=start+h*direction;
        const Array actual=(r-evaluate())/h;
        printf("  h %.1g tangent error %.6g slope %.6g\n",h,
               (actual-predicted).norm()/predicted.norm(), -r.dot(actual)/r.squaredNorm());
      }
      displacement=start;
    }
    bool accepted=false;
    const double minimum=std::ldexp(1.,-20);
    for(double alpha=1.; alpha>=minimum; alpha*=.5) {
      displacement=start+alpha*direction;
      Array candidate=evaluate();
      if(!candidate.allFinite()) continue;
      double peak=candidate.lpNorm<Eigen::Infinity>();
      if(alpha<=1./512.){
        Eigen::Index q;
        candidate.cwiseAbs().maxCoeff(&q);
        printf("  backtrack %.8g peak %.9g equation %lld norm %.10g\n",alpha,peak,(long long)q,candidate.norm());
      }
      if(peak<=tolerance*reference || candidate.norm() <= norm*(1.-1.e-4*alpha)) {
        r=std::move(candidate);
        printf("  fraction %.7g peak %.10g ratio %.10g norm %.10g\n",alpha,peak,peak/reference,r.norm());
        fflush(stdout);
        if(peak<=tolerance*reference)return true;
        accepted=true;
        break;
      }
    }
    if(!accepted) {
      displacement=start;
      evaluate();
      puts("No decreasing correction. No commit.");
      return false;
    }
  }
  return false;
}
