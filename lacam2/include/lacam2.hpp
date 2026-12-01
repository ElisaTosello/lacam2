#pragma once

#include "dist_table.hpp"
#include "graph.hpp"
#include "instance.hpp"
#include "planner.hpp"
#include "post_processing.hpp"
#include "stn.hpp"
#include "utils.hpp"

// main function
Solution solve(const Instance& ins, std::string& additional_info,
               const int verbose = 0, const Deadline* deadline = nullptr,
               std::mt19937* MT = nullptr, const Objective objective = OBJ_NONE,
               const float restart_rate = 0.001,
               const PriorityReset wp_reset = WP_RESET_EACH,
               const PriorityMode priority = PRIO_DIST,
               const bool early_rule = true, const HValue h_value = H_JOINT,
               const bool prune_windows = true,
               const DeadlineCheck deadline_check = DL_AGENT);
