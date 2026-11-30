#include "compile/dof_numbering.hpp"

#include <array>
#include <map>

#include "compile/linear_constraints.hpp"

#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>

#include "io/h5.hpp"

namespace femorax::compile {

namespace {

[[noreturn]] void invalid(const std::string& msg) { throw io::ModelError(msg); }

// Union-find with the smallest DOF id as the root, so the result does not depend on the
// order of the constraint rows.
struct UnionFind {
  std::vector<std::int32_t> parent;
  explicit UnionFind(std::int32_t n) : parent(static_cast<std::size_t>(n)) {
    std::iota(parent.begin(), parent.end(), 0);
  }
  std::int32_t find(std::int32_t a) {
    while (parent[a] != a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  }
  void join(std::int32_t a, std::int32_t b) {
    a = find(a);
    b = find(b);
    if (a == b) return;
    if (b < a) std::swap(a, b);
    parent[b] = a;
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Emulation of OpenSees' TransformationConstraintHandler (commit 955ceb0):
//   TransformationConstraintHandler::handle, TransformationDOF_Group (constructor,
//   addSP_Constraint, doneID), PlainNumberer.
// Nodes are processed in ascending tag order (OpenSees' Domain stores nodes by tag). Each
// nodal DOF ends up fixed or equal to some node's own free DOF. The result is compared
// with the constraints as written (the union-find numbering): where they differ, OpenSees
// would silently compute something else, and FemoraX refuses the model.
namespace {

constexpr std::int64_t kFixed = -1;

struct Mp {
  std::int32_t retained = -1;     // internal node index
  std::vector<std::int32_t> dofs;  // 0-based constrained (= retained) DOFs, row order
};

std::string describe(std::int64_t v, const DofNumbering& n) {
  if (v == kFixed) return "fixed";
  const auto it = std::upper_bound(n.dof_offset.begin(), n.dof_offset.end(), v) - 1;
  const auto node = static_cast<std::int32_t>(it - n.dof_offset.begin());
  return "node " + std::to_string(n.node_tag[node]) + " DOF " +
         std::to_string(v - n.dof_offset[node] + 1);
}

}  // namespace

std::vector<std::int64_t> emulate_transformation_handler(const io::Model& model,
                                                         const DofNumbering& n) {
  std::unordered_map<std::int32_t, std::int32_t> internal_of_tag;
  for (std::int32_t i = 0; i < n.num_nodes(); ++i) internal_of_tag[n.node_tag[i]] = i;
  const std::int32_t N = n.num_nodes();
  std::vector<Mp> mp(static_cast<std::size_t>(N));
  for (std::size_t r = 0; r < model.equal_dof.retained.size(); ++r) {
    Mp& m = mp[internal_of_tag.at(model.equal_dof.constrained[r])];
    m.retained = internal_of_tag.at(model.equal_dof.retained[r]);
    m.dofs.push_back(model.equal_dof.dof[r] - 1);
  }
  std::vector<std::vector<std::int32_t>> sps(static_cast<std::size_t>(N));
  for (std::size_t r = 0; r < model.fix.node.size(); ++r)
    sps[internal_of_tag.at(model.fix.node[r])].push_back(model.fix.dof[r] - 1);

  // ID arrays as OpenSees holds them: plain groups by nodal DOF; transformed groups by
  // modID position (the node's unconstrained DOFs, then its MP's DOFs). Values are a
  // node's own free DOF (its global id) or kFixed.
  std::vector<std::vector<std::int64_t>> id(static_cast<std::size_t>(N));
  std::vector<std::vector<std::int32_t>> unconstrained(static_cast<std::size_t>(N));
  for (std::int32_t i = 0; i < N; ++i) {
    const std::int32_t ndf = n.ndf[i];
    if (mp[i].retained < 0) {
      id[i].resize(static_cast<std::size_t>(ndf));
      for (std::int32_t d = 0; d < ndf; ++d) id[i][d] = n.dof_offset[i] + d;
      for (const auto s : sps[i]) id[i][s] = kFixed;  // addSP_Constraint without an MP
      continue;
    }
    const auto& D = mp[i].dofs;
    for (std::int32_t d = 0; d < ndf; ++d)
      if (std::find(D.begin(), D.end(), d) == D.end()) unconstrained[i].push_back(d);
    const auto nU = static_cast<std::int32_t>(unconstrained[i].size());
    id[i].assign(static_cast<std::size_t>(nU + D.size()), kFixed);  // retained part: -1
    for (std::int32_t p = 0; p < nU; ++p) id[i][p] = n.dof_offset[i] + unconstrained[i][p];
    for (const auto s : sps[i]) {
      // addSP_Constraint: loc = number of unconstrained DOFs below s, whatever s is.
      std::int32_t loc = 0;
      for (std::int32_t d = 0; d < s; ++d)
        if (std::find(D.begin(), D.end(), d) == D.end()) ++loc;
      id[i][loc] = kFixed;
    }
  }

  // doneID in ascending tag order: copy the retained node's current ID entries.
  std::vector<std::int32_t> by_tag(static_cast<std::size_t>(N));
  std::iota(by_tag.begin(), by_tag.end(), 0);
  std::sort(by_tag.begin(), by_tag.end(),
            [&](std::int32_t a, std::int32_t b) { return n.node_tag[a] < n.node_tag[b]; });
  for (const auto i : by_tag) {
    if (mp[i].retained < 0) continue;
    const auto nU = static_cast<std::int32_t>(unconstrained[i].size());
    const auto& other = id[mp[i].retained];
    for (std::size_t k = 0; k < mp[i].dofs.size(); ++k) {
      const std::int32_t pos = mp[i].dofs[k];
      id[i][nU + k] = pos < static_cast<std::int32_t>(other.size()) ? other[pos] : kFixed;
    }
  }

  // Nodal DOF -> value through the transformation matrix.
  std::vector<std::int64_t> value(static_cast<std::size_t>(n.num_dofs()), kFixed);
  for (std::int32_t i = 0; i < N; ++i) {
    for (std::int32_t d = 0; d < n.ndf[i]; ++d) {
      std::int64_t v;
      if (mp[i].retained < 0) {
        v = id[i][d];
      } else {
        const auto& D = mp[i].dofs;
        const auto k = std::find(D.begin(), D.end(), d);
        if (k == D.end()) {
          const auto& U = unconstrained[i];
          v = id[i][std::find(U.begin(), U.end(), d) - U.begin()];
        } else {
          v = id[i][unconstrained[i].size() + (k - D.begin())];
        }
      }
      value[n.dof_offset[i] + d] = v;
    }
  }
  return value;
}

namespace {

std::string dof_list(const std::vector<std::int32_t>& d0) {
  std::string s;
  for (std::size_t k = 0; k < d0.size(); ++k) s += (k ? " " : "") + std::to_string(d0[k] + 1);
  return s;
}

// The message when OpenSees' handler and the constraints as written disagree: which of the
// refused patterns the model contains, what OpenSees does with it, and how to fix the model.
// Harmless forms of the same patterns (a fix on a tied DOF whose retained DOF is fixed too, a
// full chain in ascending tag order) are not blamed.
std::string refusal(const io::Model& model, const DofNumbering& n, std::int32_t fail_node,
                    std::int32_t fail_dof, std::int64_t opensees_value) {
  const auto& eqd = model.equal_dof;
  std::unordered_map<std::int32_t, std::int32_t> retained_of;           // tag -> tag
  std::unordered_map<std::int32_t, std::vector<std::int32_t>> dofs_of;  // constrained tag -> DOFs
  for (std::size_t r = 0; r < eqd.retained.size(); ++r) {
    retained_of[eqd.constrained[r]] = eqd.retained[r];
    dofs_of[eqd.constrained[r]].push_back(eqd.dof[r]);
  }
  std::unordered_map<std::int64_t, char> fixed;
  for (std::size_t r = 0; r < model.fix.node.size(); ++r)
    fixed[static_cast<std::int64_t>(model.fix.node[r]) * 64 + model.fix.dof[r]] = 1;
  auto is_fixed = [&](std::int32_t tag, std::int32_t d1) {
    return fixed.count(static_cast<std::int64_t>(tag) * 64 + d1) > 0;
  };
  auto list = [](const std::vector<std::int32_t>& d1) {
    std::string s;
    for (std::size_t k = 0; k < d1.size(); ++k) s += (k ? " " : "") + std::to_string(d1[k]);
    return s;
  };
  const std::string tail = " FemoraX refuses the model rather than give a different answer "
                           "(docs/deviations.md, \"Constraint handling\").";

  // A fix on a tied DOF whose retained DOF is free: OpenSees loses the fix.
  for (std::size_t r = 0; r < model.fix.node.size(); ++r) {
    const std::int32_t C = model.fix.node[r], d1 = model.fix.dof[r];
    const auto it = dofs_of.find(C);
    if (it == dofs_of.end() || std::find(it->second.begin(), it->second.end(), d1) == it->second.end())
      continue;
    const std::int32_t R = retained_of.at(C);
    if (is_fixed(R, d1)) continue;
    return "node " + std::to_string(C) + " DOF " + std::to_string(d1) +
           " is fixed and also tied by equalDOF to node " + std::to_string(R) + " DOF " +
           std::to_string(d1) + ", which is free. OpenSees' addSP_Constraint puts the fix at a "
           "different position of the node's transformed DOFs, so in OpenSees the fix is "
           "silently lost and node " + std::to_string(C) + " moves with node " +
           std::to_string(R) + ". Fix the model: fix node " + std::to_string(R) + " DOF " +
           std::to_string(d1) + " instead (the tie then holds node " + std::to_string(C) +
           " fixed too), or remove that DOF from the tie." + tail;
  }
  // Chains: C tied to R, R tied to M.
  for (const auto& [C, R] : retained_of) {
    const auto rm = retained_of.find(R);
    if (rm == retained_of.end()) continue;
    const std::int32_t M = rm->second;
    const auto& dCR = dofs_of.at(C);
    const auto& dRM = dofs_of.at(R);
    const std::string chain = "node " + std::to_string(C) + " is tied to node " + std::to_string(R) +
                              " (DOFs " + list(dCR) + "), which is itself tied to node " +
                              std::to_string(M) + " (DOFs " + list(dRM) + "). ";
    const std::string fix = " Fix the model: tie node " + std::to_string(C) + " directly to node " +
                            std::to_string(M) + ", the final retained node.";
    if (dCR != dRM) {
      return chain + "This is a partial chain: OpenSees resolves it through node " +
             std::to_string(R) + "'s internal DOF layout, which no longer lines up with its "
             "nodal DOFs, so in OpenSees the DOFs of node " + std::to_string(C) +
             " are silently connected to the wrong DOFs (or fixed)." + fix + tail;
    }
    if (R > C) {
      return chain + "Node " + std::to_string(R) + " has a larger tag than node " +
             std::to_string(C) + ": OpenSees processes nodes in ascending tag order and reads "
             "node " + std::to_string(R) + "'s equation numbers before they are set, so in "
             "OpenSees node " + std::to_string(C) + " is silently fixed." + fix + tail;
    }
  }
  const std::string what_os =
      opensees_value == kFixed ? std::string("fixed") : "equal to " + describe(opensees_value, n);
  return "node " + std::to_string(n.node_tag[fail_node]) + " DOF " + std::to_string(fail_dof + 1) +
         ": OpenSees' Transformation handler would make this DOF " + what_os +
         ", which is not what the fix and equalDOF constraints say. Tie every node directly to "
         "its final retained node, and fix retained nodes rather than tied DOFs." + tail;
}

// Compare with the numbering: same fixed set, and OpenSees values and FemoraX equations in
// one-to-one correspondence. Throws on the first DOF where they differ.
void check_against_transformation_handler(const io::Model& model, const DofNumbering& n) {
  const auto value = emulate_transformation_handler(model, n);
  std::unordered_map<std::int64_t, std::int32_t> eq_of_value;
  std::unordered_map<std::int32_t, std::int64_t> value_of_eq;
  for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
    for (std::int32_t d = 0; d < n.ndf[i]; ++d) {
      const std::int64_t v = value[n.dof_offset[i] + d];
      const std::int32_t e = n.equation(i, d);
      if (e >= n.num_equations) continue;  // an exactly constrained DOF (its own rules below)
      bool same = (v == kFixed) == (e < 0);
      if (same && e >= 0) {
        const auto [a, fa] = eq_of_value.emplace(v, e);
        const auto [b, fb] = value_of_eq.emplace(e, v);
        same = a->second == e && b->second == v;
      }
      if (!same) throw io::ModelError(refusal(model, n, i, d, v));
    }
  }
}

}  // namespace

std::vector<std::int32_t> file_order(const io::Model& model) {
  std::vector<std::int32_t> order(model.nodes.size());
  std::iota(order.begin(), order.end(), 0);
  return order;
}

DofNumbering number_dofs(const io::Model& model, const std::vector<std::int32_t>& node_order,
                         bool check_opensees) {
  const auto N = static_cast<std::int32_t>(model.nodes.size());
  if (static_cast<std::int32_t>(node_order.size()) != N) invalid("node order has the wrong size");

  DofNumbering out;
  out.node_model_index = node_order;
  out.node_tag.resize(N);
  out.ndf.resize(N);
  out.dof_offset.assign(N + 1, 0);
  std::unordered_map<std::int32_t, std::int32_t> internal_of_tag;
  internal_of_tag.reserve(static_cast<std::size_t>(N));
  {
    std::vector<char> seen(static_cast<std::size_t>(N), 0);
    for (std::int32_t i = 0; i < N; ++i) {
      const std::int32_t m = node_order[i];
      if (m < 0 || m >= N || seen[m]) invalid("node order is not a permutation");
      seen[m] = 1;
      out.node_tag[i] = model.nodes.tags[m];
      out.ndf[i] = model.nodes.ndf[m];
      internal_of_tag[out.node_tag[i]] = i;
    }
  }
  std::int64_t total = 0;
  for (std::int32_t i = 0; i < N; ++i) {
    total += out.ndf[i];
    if (total > INT32_MAX) invalid("more than 2^31 DOFs: 32-bit DOF indices overflow");
    out.dof_offset[i + 1] = static_cast<std::int32_t>(total);
  }
  const std::int32_t ndof = out.num_dofs();
  auto dof_id = [&](std::int32_t tag, std::int32_t dof1) {
    return out.dof_offset[internal_of_tag.at(tag)] + (dof1 - 1);
  };

  // --- Constraint rules (OpenSees TransformationConstraintHandler) -------------------
  const auto& eqd = model.equal_dof;
  // One equalDOF command (one OpenSees MP constraint) per constrained node: the handler
  // applies only the first command that names a node. A command is a `command` value
  // (schema 0.2) or, without it, a (retained, constrained) pair.
  {
    struct Cmd {
      std::int64_t id;
      std::int32_t retained;
      std::vector<std::int32_t> dofs;
    };
    std::unordered_map<std::int32_t, std::vector<Cmd>> cmds;  // constrained tag -> commands
    for (std::size_t r = 0; r < eqd.retained.size(); ++r) {
      const std::int64_t id = eqd.command.empty() ? -1 - static_cast<std::int64_t>(eqd.retained[r])
                                                  : static_cast<std::int64_t>(eqd.command[r]);
      auto& list = cmds[eqd.constrained[r]];
      auto it = std::find_if(list.begin(), list.end(), [&](const Cmd& c) { return c.id == id; });
      if (it == list.end()) {
        list.push_back({id, eqd.retained[r], {}});
        it = list.end() - 1;
      }
      it->dofs.push_back(eqd.dof[r] - 1);
    }
    for (const auto& [c, list] : cmds) {
      if (list.size() < 2) continue;
      std::string ties;
      for (std::size_t k = 0; k < list.size(); ++k)
        ties += (k ? (k + 1 == list.size() ? " and " : ", ") : "") + std::string("node ") +
                std::to_string(list[k].retained) + " (DOFs " + dof_list(list[k].dofs) + ")";
      invalid("node " + std::to_string(c) + " is constrained by " + std::to_string(list.size()) +
              " equalDOF commands: to " + ties + ". OpenSees' Transformation handler applies "
              "only the first MP constraint on a node and silently ignores the others, so the "
              "later ties would have no effect in OpenSees. Fix the model: tie node " +
              std::to_string(c) + " with one equalDOF command, to one retained node, listing all "
              "its DOFs (equalDOF " + std::to_string(list[0].retained) + " " + std::to_string(c) +
              " 1 2 3). FemoraX refuses the model rather than give a different answer "
              "(docs/deviations.md, \"Constraint handling\").");
    }
  }
  // --- Groups and equations ------------------------------------------------------------
  UnionFind uf(ndof);
  for (std::size_t r = 0; r < eqd.retained.size(); ++r)
    uf.join(dof_id(eqd.retained[r], eqd.dof[r]), dof_id(eqd.constrained[r], eqd.dof[r]));

  std::vector<char> fixed_root(static_cast<std::size_t>(ndof), 0);
  for (std::size_t r = 0; r < model.fix.node.size(); ++r)
    fixed_root[uf.find(dof_id(model.fix.node[r], model.fix.dof[r]))] = 1;

  // --- Exact linear constraints (u = T q) ---------------------------------------------
  std::vector<LinearConstraint> lin;
  {
    auto coords = [&](std::int32_t tag) {
      const auto m = static_cast<std::size_t>(out.node_model_index[static_cast<std::size_t>(internal_of_tag.at(tag))]);
      return std::array<double, 3>{model.nodes.coords[3 * m], model.nodes.coords[3 * m + 1], model.nodes.coords[3 * m + 2]};
    };
    auto node_of = [&](std::int32_t tag, const std::string& what) {
      const auto it = internal_of_tag.find(tag);
      if (it == internal_of_tag.end()) invalid(what + ": node " + std::to_string(tag) + " does not exist");
      return it->second;
    };
    auto need_ndf = [&](std::int32_t tag, int ndf, const std::string& what) {
      if (out.ndf[static_cast<std::size_t>(node_of(tag, what))] != ndf)
        invalid(what + ": node " + std::to_string(tag) + " needs " + std::to_string(ndf) + " DOFs");
    };
    for (const auto& l : model.rigid_links) {
      const std::string what = "rigidLink " + l.type + " " + std::to_string(l.master) + " " + std::to_string(l.slave);
      const auto m = out.dof_offset[node_of(l.master, what)], sl = out.dof_offset[node_of(l.slave, what)];
      if (l.type == "beam") {
        need_ndf(l.master, 6, what);
        need_ndf(l.slave, 6, what);
        rigid_link_beam(m, sl, coords(l.master), coords(l.slave), lin, what);
      } else if (l.type == "bar") {
        rigid_link_bar(m, sl, lin, what);
      } else {
        invalid(what + ": the type must be beam or bar");
      }
    }
    for (const auto& dg : model.rigid_diaphragms)
      for (const auto sl : dg.slaves) {
        const std::string what = "rigidDiaphragm " + std::to_string(dg.perp) + " " + std::to_string(dg.master) +
                                 " (slave " + std::to_string(sl) + ")";
        need_ndf(dg.master, 6, what);
        need_ndf(sl, 6, what);
        rigid_diaphragm(dg.perp, out.dof_offset[node_of(dg.master, what)], out.dof_offset[node_of(sl, what)],
                        coords(dg.master), coords(sl), lin, what);
      }
    if (!model.embedded_nodes.empty()) {
      std::unordered_map<std::int32_t, std::pair<std::size_t, std::size_t>> element_at;  // tag -> (group, index)
      for (std::size_t g = 0; g < model.elements.size(); ++g)
        for (std::size_t e = 0; e < model.elements[g].size(); ++e) element_at[model.elements[g].tags[e]] = {g, e};
      for (const auto& en : model.embedded_nodes) {
        if (en.host == -1) {  // four corners (schema 1.2): the tetrahedron's barycentric weights
          const std::string what = "embedded node " + std::to_string(en.node) + " in the corners " +
                                   std::to_string(en.corners[0]) + " " + std::to_string(en.corners[1]) + " " +
                                   std::to_string(en.corners[2]) + " " + std::to_string(en.corners[3]);
          std::int32_t corner[4];
          double xe[4][3];
          for (int a = 0; a < 4; ++a) {
            const auto t = en.corners[static_cast<std::size_t>(a)];
            corner[a] = out.dof_offset[node_of(t, what)];
            const auto xa = coords(t);
            for (int k = 0; k < 3; ++k) xe[a][k] = xa[static_cast<std::size_t>(k)];
          }
          if (en.rot) need_ndf(en.node, 6, what);
          embedded_in_tet4(corner, xe, out.dof_offset[node_of(en.node, what)], coords(en.node), en.rot, lin, what);
          continue;
        }
        const std::string what = "embedded node " + std::to_string(en.node) + " in element " + std::to_string(en.host);
        const auto it = element_at.find(en.host);
        if (it == element_at.end()) invalid(what + ": the host element does not exist");
        const auto& grp = model.elements[it->second.first];
        if (grp.type != io::ElementType::StdBrick && grp.type != io::ElementType::SSPbrick)
          throw io::UnsupportedComponent("unsupported component: " + what + ": the host must be an 8-node brick "
                                         "(stdBrick, SSPbrick) so far");
        const int nn = io::node_count(grp);
        std::int32_t host[8];
        double xe[8][3];
        for (int a = 0; a < nn; ++a) {
          const std::int32_t t = grp.connectivity[it->second.second * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)];
          host[a] = out.dof_offset[node_of(t, what)];
          const auto xa = coords(t);
          for (int k = 0; k < 3; ++k) xe[a][k] = xa[static_cast<std::size_t>(k)];
        }
        const auto c = node_of(en.node, what);
        if (en.rot) need_ndf(en.node, 6, what);
        embedded_in_hex8(host, xe, out.dof_offset[c], coords(en.node), en.rot, lin, what);
      }
    }
    // Weighted sums given directly: the spring's shadows (massless: lumped rows) and the beam DOFs of OpenSees'
    // embedded beam interface (exact rows: the pile's mass as an exact block).
    for (const auto& w : model.weighted_dofs) {
      const std::string what = "weighted DOF " + std::to_string(w.dof + 1) + " of node " + std::to_string(w.node);
      const auto has_dof = [&](std::int32_t tag, int dof) {
        if (dof < 0 || dof >= out.ndf[static_cast<std::size_t>(node_of(tag, what))])
          invalid(what + ": node " + std::to_string(tag) + " has no DOF " + std::to_string(dof + 1));
      };
      has_dof(w.node, w.dof);
      LinearConstraint c;
      c.dof = out.dof_offset[node_of(w.node, what)] + w.dof;
      c.source = what;
      c.exact = w.exact;
      for (const auto& t : w.terms) {
        has_dof(t.node, t.dof);
        c.terms.emplace_back(out.dof_offset[node_of(t.node, what)] + t.dof, t.weight);
      }
      lin.push_back(std::move(c));
    }
  }
  std::vector<char> switch_dof(static_cast<std::size_t>(ndof), 0);
  for (const auto& w : model.weighted_dofs)
    if (w.switchable) {
      const auto it = internal_of_tag.find(w.node);
      if (it != internal_of_tag.end()) switch_dof[static_cast<std::size_t>(out.dof_offset[static_cast<std::size_t>(it->second)] + w.dof)] = 1;
    }
  const ResolvedConstraints rc = resolve_constraints(ndof, lin);
  std::vector<char> constrained(static_cast<std::size_t>(ndof), 0);
  {
    // A constrained DOF has its own rule: not tied by equalDOF as well, not fixed.
    std::vector<std::int32_t> group_size(static_cast<std::size_t>(ndof), 0);
    for (std::int32_t a = 0; a < ndof; ++a) ++group_size[static_cast<std::size_t>(uf.find(a))];
    for (std::size_t r = 0; r < rc.rows(); ++r) {
      const auto d = rc.dof[r];
      const auto root = uf.find(d);
      const std::string what = lin.empty() ? "" : std::string("the DOF ") + std::to_string(d);
      if (group_size[static_cast<std::size_t>(root)] > 1)
        invalid("a DOF constrained by a rigid link, diaphragm or embedded node is also tied by equalDOF (" + what +
                "): constrain it once");
      if (fixed_root[static_cast<std::size_t>(root)])
        invalid("a DOF constrained by a rigid link, diaphragm or embedded node is also fixed (" + what +
                "): constrain it once");
      constrained[static_cast<std::size_t>(d)] = 1;
    }
  }

  // DOF ids increase with the internal node order, and each root is its group's smallest
  // id, so numbering roots in id order numbers groups by their smallest DOF.
  out.eq.assign(static_cast<std::size_t>(ndof), -1);
  std::vector<std::int32_t> eq_of_root(static_cast<std::size_t>(ndof), -1);
  std::int32_t next = 0;
  for (std::int32_t a = 0; a < ndof; ++a) {
    const std::int32_t root = uf.find(a);
    if (fixed_root[root] || constrained[static_cast<std::size_t>(a)]) continue;
    if (eq_of_root[root] < 0) eq_of_root[root] = next++;
    out.eq[a] = eq_of_root[root];
  }
  out.num_equations = next;
  // The constrained DOFs' slots and their rows in equations (rows in ascending DOF order).
  out.num_slots = next;
  for (std::size_t r = 0; r < rc.rows(); ++r) {
    out.eq[static_cast<std::size_t>(rc.dof[r])] = out.num_slots++;
    std::map<std::int32_t, double> row;
    for (auto k = rc.start[r]; k < rc.start[r + 1]; ++k) {
      const auto e = out.eq[static_cast<std::size_t>(rc.term_dof[static_cast<std::size_t>(k)])];
      if (e >= 0) row[e] += rc.term_weight[static_cast<std::size_t>(k)];  // a fixed DOF drops out
    }
    for (const auto& [e, w] : row) {
      out.con_eq.push_back(e);
      out.con_weight.push_back(w);
    }
    out.con_start.push_back(static_cast<std::int64_t>(out.con_eq.size()));
    out.con_exact.push_back(rc.exact[r]);
    out.con_switch.push_back(switch_dof[static_cast<std::size_t>(rc.dof[r])]);
  }

  if (check_opensees) check_against_transformation_handler(model, out);
  return out;
}

}  // namespace femorax::compile
