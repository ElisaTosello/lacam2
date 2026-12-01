/*
 * lacam-star
 */

#pragma once

#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "stn.hpp"
#include "utils.hpp"

// objective function
enum Objective { OBJ_NONE, OBJ_MAKESPAN, OBJ_SUM_OF_LOSS };
std::ostream& operator<<(std::ostream& os, const Objective objective);

// when the PIBT priority of an agent with waypoints is reset
enum PriorityReset {
  WP_RESET_FINAL,  // only when the whole sequence is completed
  WP_RESET_EACH    // also when reaching each intermediate waypoint
};
std::ostream& operator<<(std::ostream& os, const PriorityReset reset);

// how the PIBT order of the agents is set
enum PriorityMode {
  PRIO_DIST,  // distance to go, elevated by one per step (PIBT)
  PRIO_SLACK,  // slack w.r.t. the deadlines from a target makespan, see HNode
  // PIBT elevation as PRIO_DIST, the value at the root and at each reached
  // waypoint from the slack instead of the distance, see HNode; without
  // waypoints and STN, the same order as PRIO_DIST
  PRIO_SLACK_PIBT
};
std::ostream& operator<<(std::ostream& os, const PriorityMode mode);

// h-value (lower bound on the remaining cost), see get_h_value; the three
// are the same without STN
enum HValue {
  H_NAIVE,  // distance along the sequence, temporal constraints ignored
  H_AGENT,  // each agent alone with its own waits (time_to_go)
  H_JOINT   // all the agents together, also waiting for each other
};
std::ostream& operator<<(std::ostream& os, const HValue h);

// check of the absolute deadlines on each new state, see meets_deadlines;
// the search is complete with each, a missed deadline is always detected
// when it happens (advance_state)
enum DeadlineCheck {
  DL_NONE,   // no lookahead
  DL_AGENT,  // each agent alone with its own waits (time_to_go)
  DL_JOINT   // all the agents together, also waiting for each other
};
std::ostream& operator<<(std::ostream& os, const DeadlineCheck c);

// hash of a high-level search state: locations, waypoint progress and
// time windows
uint hash_state(const Config& C, const std::vector<uint>& K,
                const Windows& W = Windows());

// PIBT agent
struct Agent {
  const uint id;
  Vertex* v_now;   // current location
  Vertex* v_next;  // next location
  Agent(uint _id) : id(_id), v_now(nullptr), v_next(nullptr) {}
};
using Agents = std::vector<Agent*>;

// low-level node: constraint "agent who goes to where", plus the constraints
// of its ancestors; ancestors are shared, so the memory per node is constant
// instead of O(depth)
struct LNode;
using LNodePtr = std::shared_ptr<LNode>;
struct LNode {
  const LNodePtr parent;
  const uint who;
  Vertex* const where;
  const uint depth;
  LNode(LNodePtr _parent = nullptr, uint i = 0,
        Vertex* v = nullptr);  // who and where
};

// high-level node
struct HNode {
  static uint HNODE_CNT;  // count #(high-level node)
  const Config C;
  const std::vector<uint> K;  // waypoint progress, see advance_K
  const Windows W;            // time windows, see advance_state

  // tree
  HNode* parent;
  std::set<HNode*> neighbor;
  const uint t;  // time step when created, i.e., depth of the first parent

  // costs
  uint g;  // g-value (might be updated)
  uint h;  // h-value, valid if h_ready (see Planner::f_value)
  uint f;  // g + h (might be updated), valid if h_ready
  bool h_ready;

  // for low-level search
  std::vector<float> priorities;
  std::vector<uint> order;
  std::queue<LNodePtr> search_tree;

  // deadlines (waypoint_deadlines) != nullptr and !elevate: slack-based
  // order, agents by increasing slack(i) = dl[i][K[i]] - (t + dist(C[i],
  // next waypoint)), ties by the order of the parent, agents done last;
  // reset is ignored.
  // Otherwise PIBT priorities: a base value at the root, +1 per step, the
  // fractional part when done or at a reached waypoint (reset). The base is
  // the distance to go along the sequence divided by N; with deadlines and
  // elevate (slack_pibt) it is (T - slack) / N, slack = dl - (t + dist(C[i],
  // next waypoint)), and it is recomputed at each reached waypoint instead of
  // keeping the fractional part (done: fractional part), also when the agent
  // has to wait there; the 'early' rule as dist from the next step on.
  // fw: earliest_times of this state if already computed (for the h-value),
  // reused by the recomputation of T; nullptr: computed when needed.
  // early_rule: with STN, an agent that would reach its next waypoint before
  // it can register it keeps its priority (no +1); false: always +1.
  // T and dl: T* and dl[i][K[i]] of waypoint_deadlines; with absolute
  // deadlines in the STN, recomputed from this node (node_deadlines). Without
  // STN, T* - dl[i][k] is the remaining travel: the root is the same as dist.
  HNode(const Config& _C, const std::vector<uint>& _K, const Windows& _W,
        const Instance* ins, DistTable& D, HNode* _parent, const uint _g,
        const uint _h, const PriorityReset reset = WP_RESET_EACH,
        const std::vector<std::vector<int> >* deadlines = nullptr,
        const bool elevate = false, const bool early_rule = true,
        const EarliestTimes* fw = nullptr);
  ~HNode();
};
using HNodes = std::vector<HNode*>;

// explored high-level nodes, keyed by (C, K, W)
// the key is not copied: candidates with the same hash are compared with the
// node's own C and K, which halves the memory per node for large N
struct Explored {
  std::unordered_multimap<uint, HNode*> table;  // hash -> node
  HNode* find(const Config& C, const std::vector<uint>& K, const Windows& W,
              uint hash) const;
  void insert(HNode* H, uint hash) { table.emplace(hash, H); }
  size_t size() const { return table.size(); }
};

struct Planner {
  const Instance* ins;
  const Deadline* deadline;
  std::mt19937* MT;
  const int verbose;

  // hyper parameters
  const Objective objective;
  const float RESTART_RATE;  // random restart
  const PriorityReset WP_RESET;
  const PriorityMode PRIORITY;
  const bool EARLY;  // 'early' rule of the PIBT priorities, see HNode
  const HValue H_VALUE;
  const bool PRUNE_WINDOWS;  // merge equivalent states, see prune_windows
  const DeadlineCheck DEADLINE_CHECK;

  // solver utils
  const uint N;       // number of agents
  const uint V_size;  // number o vertices
  DistTable D;
  uint loop_cnt;      // auxiliary
  // PRIO_SLACK: target makespan, max of the completion lower bounds, and
  // the deadline of each waypoint w.r.t. it (computed once)
  int target_makespan;
  std::vector<std::vector<int> > wp_deadline;
  // anytime profile: "elapsed_ms:cost:makespan" at the first solution and at
  // each improvement, reported in additional_info as "anytime=..."
  std::string anytime_log;
  void log_anytime(HNode* H_goal);

  // used in PIBT
  std::vector<std::array<Vertex*, 5> > C_next;  // next locations, used in PIBT
  std::vector<float> tie_breakers;              // random values, used in PIBT
  Agents A;
  Agents occupied_now;                          // for quick collision checking
  Agents occupied_next;                         // for quick collision checking
  const std::vector<uint>* K_cur;  // waypoint progress of the expanded node
  std::vector<uint> slot_cur;      // DistTable slot of the current waypoints
  const std::vector<uint> K_last;  // m_i - 1, i.e., heading to final goal

  Planner(const Instance* _ins, const Deadline* _deadline, std::mt19937* _MT,
          const int _verbose = 0,
          // other parameters
          const Objective _objective = OBJ_NONE,
          const float _restart_rate = 0.001,
          const PriorityReset _wp_reset = WP_RESET_EACH,
          const PriorityMode _priority = PRIO_DIST,
          const bool _early_rule = true, const HValue _h_value = H_JOINT,
          const bool _prune_windows = true,
          const DeadlineCheck _deadline_check = DL_AGENT);
  ~Planner();
  Solution solve(std::string& additional_info);
  void expand_lowlevel_tree(HNode* H, const LNodePtr& L);
  void rewrite(HNode* H_from, HNode* T, HNode* H_goal,
               std::stack<HNode*>& OPEN);
  uint get_edge_cost(HNode* H_from, const Config& C2);
  uint get_edge_cost(HNode* H_from, HNode* H_to);
  // f = g + h of H; the h-value is computed here the first time, it is not
  // needed before the first solution (H->h_ready false until then)
  uint f_value(HNode* H);
  // lower bound on the remaining cost, 0 without objective: max (makespan)
  // or sum (sum of loss) of the completion times of the agents, by H_VALUE:
  // naive, the distance along the sequence; agent, time_to_go; joint, from
  // earliest_times (fw: already computed, or nullptr), i.e., also with the
  // waits for the events of the other agents. Without STN, all D.h.
  uint get_h_value(const Config& C, const std::vector<uint>& K,
                   const Windows& W, const EarliestTimes* fw = nullptr);
  // with absolute deadlines in the STN, by DEADLINE_CHECK: every agent can
  // still meet them, alone (agent) or also waiting for the others (joint,
  // from earliest_times; fw: already computed, or nullptr); always true with
  // none
  bool meets_deadlines(const Config& C, const std::vector<uint>& K,
                       const Windows& W, const EarliestTimes* fw = nullptr);
  bool is_goal(const Config& C, const std::vector<uint>& K) const;
  // agent i completed its sequence and stays at its final goal v
  inline bool is_done_at(uint i, Vertex* v) const
  {
    return (*K_cur)[i] == K_last[i] && ins->goals[i] == v;
  }
  // distance to the current waypoint, used to rank moves in PIBT
  inline uint dist_cur(uint i, Vertex* v)
  {
    return D.get_slot(slot_cur[i], v->id);
  }
  bool get_new_config(HNode* H, const LNodePtr& L);
  std::vector<LNode*> L_chain;  // constraints of a low-level node, root first
  bool funcPIBT(Agent* ai);

  // swap operation
  Agent* swap_possible_and_required(Agent* ai);
  bool is_swap_required(const uint pusher, const uint puller,
                        Vertex* v_pusher_origin, Vertex* v_puller_origin);
  bool is_swap_possible(Vertex* v_pusher_origin, Vertex* v_puller_origin);

  // utilities
  template <typename... Body>
  void solver_info(const int level, Body&&... body)
  {
    if (verbose < level) return;
    std::cout << "elapsed:" << std::setw(6) << elapsed_ms(deadline) << "ms"
              << "  loop_cnt:" << std::setw(8) << loop_cnt
              << "  node_cnt:" << std::setw(8) << HNode::HNODE_CNT << "\t";
    info(level, verbose, (body)...);
  }
};
