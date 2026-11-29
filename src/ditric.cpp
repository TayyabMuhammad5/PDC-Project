#include "dist_graph.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <utility>
#include <vector>
namespace {
size_t get_peak_rss_kb() {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return 0;
    return static_cast<size_t>(ru.ru_maxrss);
}
int checked_mpi_count(size_t n, const char *what) {
    if (n > static_cast<size_t>(INT_MAX))
        throw std::runtime_error(std::string("MPI count exceeds INT_MAX in ") + what);
    return static_cast<int>(n);
}
int build_displacements(const std::vector<int> &counts, std::vector<int> &displs, const char *what) {
    int64_t total = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        if (total > INT_MAX)
            throw std::runtime_error(std::string("MPI displacement exceeds INT_MAX in ") + what);
        displs[i] = static_cast<int>(total);
        total += counts[i];
    }
    if (total > INT_MAX)
        throw std::runtime_error(std::string("MPI total count exceeds INT_MAX in ") + what);
    return static_cast<int>(total);
}
// Time spent waiting in a barrier placed right before a collective (= load imbalance).
void timed_barrier(MPI_Comm comm, double &wait_sec) {
    const double ts = MPI_Wtime();
    MPI_Barrier(comm);
    wait_sec += MPI_Wtime() - ts;
}
struct DegreeInfo {
    std::unordered_map<int64_t, int64_t> ghost_degree;
    int64_t get(const DistCSR &g, int64_t v) const {
        int64_t begin = g.vtx_dist[g.rank];
        int64_t end = g.vtx_dist[g.rank + 1];
        if (v >= begin && v < end)
            return g.local_deg.at(static_cast<size_t>(v - begin));
        auto it = ghost_degree.find(v);
        if (it == ghost_degree.end())
            throw std::runtime_error("Missing ghost degree for vertex " + std::to_string(v));
        return it->second;
    }
};
DegreeInfo exchange_ghost_degrees(const DistCSR &g, MPI_Comm comm, uint64_t &bytes_sent,
                                  uint64_t &messages_sent, double &wait_sec, double &comm_sec) {
    DegreeInfo result;
    const int p = g.num_ranks;
    std::vector<std::vector<int64_t>> requests(p);
    for (int64_t v = g.vtx_dist[g.rank]; v < g.vtx_dist[g.rank + 1]; ++v) {
        int64_t li = v - g.vtx_dist[g.rank];
        for (int64_t k = g.row_ptr[li]; k < g.row_ptr[li + 1]; ++k) {
            int64_t u = g.adj[k];
            int owner = g.owner_of(u);
            if (owner != g.rank)
                requests[owner].push_back(u);
        }
    }
    std::vector<int> send_counts(p, 0), recv_counts(p, 0), send_displs(p, 0), recv_displs(p, 0);
    for (int r = 0; r < p; ++r) {
        auto &ids = requests[r];
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        send_counts[r] = checked_mpi_count(ids.size(), "ghost requests");
    }
    int send_total = build_displacements(send_counts, send_displs, "ghost requests");
    timed_barrier(comm, wait_sec);
    double ts = MPI_Wtime();
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);
    comm_sec += MPI_Wtime() - ts;
    int recv_total = build_displacements(recv_counts, recv_displs, "ghost responses");
    std::vector<int64_t> send_ids(send_total);
    for (int r = 0; r < p; ++r)
        std::copy(requests[r].begin(), requests[r].end(), send_ids.begin() + send_displs[r]);
    std::vector<int64_t> received_ids(recv_total);
    int64_t dummy = 0;
    ts = MPI_Wtime();
    MPI_Alltoallv(send_ids.empty() ? &dummy : send_ids.data(), send_counts.data(), send_displs.data(),
                  MPI_INT64_T, received_ids.empty() ? &dummy : received_ids.data(), recv_counts.data(),
                  recv_displs.data(), MPI_INT64_T, comm);
    comm_sec += MPI_Wtime() - ts;
    std::vector<int64_t> returned_degrees(recv_total);
    int64_t local_begin = g.vtx_dist[g.rank];
    int64_t local_end = g.vtx_dist[g.rank + 1];
    for (int i = 0; i < recv_total; ++i) {
        int64_t v = received_ids[i];
        if (v < local_begin || v >= local_end)
            throw std::runtime_error("Received request for a vertex not owned by this rank");
        returned_degrees[i] = g.local_deg[v - local_begin];
    }
    std::vector<int64_t> ghost_degrees(send_total);
    ts = MPI_Wtime();
    MPI_Alltoallv(returned_degrees.empty() ? &dummy : returned_degrees.data(), recv_counts.data(),
                  recv_displs.data(), MPI_INT64_T, ghost_degrees.empty() ? &dummy : ghost_degrees.data(),
                  send_counts.data(), send_displs.data(), MPI_INT64_T, comm);
    comm_sec += MPI_Wtime() - ts;
    for (int r = 0; r < p; ++r) {
        int offset = send_displs[r];
        for (size_t j = 0; j < requests[r].size(); ++j)
            result.ghost_degree.emplace(requests[r][j], ghost_degrees[offset + j]);
    }
    uint64_t items = static_cast<uint64_t>(send_total) + static_cast<uint64_t>(recv_total);
    bytes_sent += items * sizeof(int64_t);
    for (int r = 0; r < p; ++r) {
        if (send_counts[r] > 0)
            ++messages_sent;
        if (recv_counts[r] > 0)
            ++messages_sent;
    }
    return result;
}
bool comes_before(int64_t u, int64_t v, const DegreeInfo &degrees, const DistCSR &g, bool use_degree_order) {
    if (use_degree_order) {
        int64_t du = degrees.get(g, u);
        int64_t dv = degrees.get(g, v);
        if (du != dv)
            return du < dv;
    }
    return u < v;
}
using ForwardAdj = std::vector<std::vector<int64_t>>;
ForwardAdj build_forward_adjacency(const DistCSR &g, const DegreeInfo &degrees, bool use_degree_order) {
    int64_t begin = g.vtx_dist[g.rank];
    int64_t nlocal = g.local_n();
    ForwardAdj forward(nlocal);
    auto less_by_order = [&](int64_t a, int64_t b) {
        return comes_before(a, b, degrees, g, use_degree_order);
    };
    for (int64_t li = 0; li < nlocal; ++li) {
        int64_t v = begin + li;
        auto &out = forward[li];
        for (int64_t k = g.row_ptr[li]; k < g.row_ptr[li + 1]; ++k) {
            int64_t u = g.adj[k];
            if (comes_before(v, u, degrees, g, use_degree_order))
                out.push_back(u);
        }
        std::sort(out.begin(), out.end(), less_by_order);
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
    return forward;
}
} // namespace
RunMetrics run_ditric_step1(const DistCSR &g, bool use_degree_order, MPI_Comm comm) {
    RunMetrics m;
    const int p = g.num_ranks;
    double wait_sec = 0.0, comm_sec = 0.0;
    MPI_Barrier(comm); // common start line for all ranks (not counted as wait)
    const double t0 = MPI_Wtime();
    const int64_t local_begin = g.vtx_dist[g.rank];
    const int64_t nlocal = g.local_n();
    DegreeInfo degrees;
    if (use_degree_order)
        degrees = exchange_ghost_degrees(g, comm, m.bytes_sent, m.messages_sent, wait_sec, comm_sec);
    ForwardAdj forward = build_forward_adjacency(g, degrees, use_degree_order);
    uint64_t local_triangles = 0;
    uint64_t local_wedges = 0;
    std::vector<std::vector<int64_t>> outgoing(p);
    for (int64_t li = 0; li < nlocal; ++li) {
        const auto &nv = forward[li];
        for (size_t i = 0; i < nv.size(); ++i) {
            const int64_t u = nv[i];
            const size_t k = nv.size() - i - 1; // only vertices AFTER u can close a triangle with (v,u)
            if (k == 0)
                continue;
            local_wedges += k; // candidate pairs {u,w} tested
            const int owner = g.owner_of(u);
            if (owner == g.rank) {
                const int64_t ui = u - local_begin;
                const int64_t *b = g.adj.data() + g.row_ptr[ui];
                const int64_t *e = g.adj.data() + g.row_ptr[ui + 1];
                for (size_t j = i + 1; j < nv.size(); ++j)
                    if (std::binary_search(b, e, nv[j]))
                        ++local_triangles;
            } else {
                auto &d = outgoing[owner];
                d.push_back(u);
                d.push_back(static_cast<int64_t>(k));
                d.insert(d.end(), nv.begin() + i + 1, nv.end());
            }
        }
    }
    std::vector<int> send_counts(p, 0), recv_counts(p, 0), send_displs(p, 0), recv_displs(p, 0);
    for (int r = 0; r < p; ++r)
        send_counts[r] = checked_mpi_count(outgoing[r].size(), "Step 1 candidate packets");
    int send_total = build_displacements(send_counts, send_displs, "Step 1 send packets");
    timed_barrier(comm, wait_sec);
    double tc = MPI_Wtime();
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);
    comm_sec += MPI_Wtime() - tc;
    int recv_total = build_displacements(recv_counts, recv_displs, "Step 1 receive packets");
    std::vector<int64_t> send_buffer(send_total);
    for (int r = 0; r < p; ++r)
        std::copy(outgoing[r].begin(), outgoing[r].end(), send_buffer.begin() + send_displs[r]);
    std::vector<int64_t> recv_buffer(recv_total);
    int64_t dummy = 0;
    tc = MPI_Wtime();
    MPI_Alltoallv(send_buffer.empty() ? &dummy : send_buffer.data(), send_counts.data(), send_displs.data(),
                  MPI_INT64_T, recv_buffer.empty() ? &dummy : recv_buffer.data(), recv_counts.data(),
                  recv_displs.data(), MPI_INT64_T, comm);
    comm_sec += MPI_Wtime() - tc;
    m.bytes_sent += static_cast<uint64_t>(send_total) * sizeof(int64_t);
    for (int r = 0; r < p; ++r)
        if (send_counts[r] > 0)
            ++m.messages_sent;
    for (int src = 0; src < p; ++src) {
        size_t pos = recv_displs[src];
        size_t end = pos + recv_counts[src];
        while (pos < end) {
            if (end - pos < 2)
                throw std::runtime_error("Malformed Step 1 packet header");
            int64_t u = recv_buffer[pos++];
            int64_t len64 = recv_buffer[pos++];
            if (len64 < 0 || static_cast<uint64_t>(len64) > end - pos)
                throw std::runtime_error("Malformed Step 1 packet length");
            int64_t ui = u - local_begin;
            if (ui < 0 || ui >= nlocal)
                throw std::runtime_error("Packet delivered to incorrect owner");
            const int64_t *b = g.adj.data() + g.row_ptr[ui];
            const int64_t *e = g.adj.data() + g.row_ptr[ui + 1];
            for (int64_t j = 0; j < len64; ++j)
                if (std::binary_search(b, e, recv_buffer[pos + j]))
                    ++local_triangles;
            // wedges for this packet were already counted by the sender (local_wedges += k)
            pos += static_cast<size_t>(len64);
        }
    }
    uint64_t global_triangles = 0, global_wedges = 0, global_bytes = 0, global_messages = 0;
    MPI_Allreduce(&local_triangles, &global_triangles, 1, MPI_UINT64_T, MPI_SUM, comm);
    MPI_Allreduce(&local_wedges, &global_wedges, 1, MPI_UINT64_T, MPI_SUM, comm);
    MPI_Allreduce(&m.bytes_sent, &global_bytes, 1, MPI_UINT64_T, MPI_SUM, comm);
    MPI_Allreduce(&m.messages_sent, &global_messages, 1, MPI_UINT64_T, MPI_SUM, comm);
    const double local_elapsed = MPI_Wtime() - t0;
    double max_elapsed = 0.0;
    MPI_Allreduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, comm);
    double local_t[3] = {local_elapsed, comm_sec, wait_sec}, max_t[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(local_t, max_t, 3, MPI_DOUBLE, MPI_MAX, comm);
    max_elapsed = max_t[0];
    unsigned long long local_rss = static_cast<unsigned long long>(get_peak_rss_kb());
    unsigned long long max_rss = 0;
    MPI_Allreduce(&local_rss, &max_rss, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    // Every rank returns the same globally reduced metrics (interface contract).
    m.triangles = global_triangles;
    m.wedges_examined = global_wedges;
    m.bytes_sent = global_bytes;
    m.messages_sent = global_messages;
    m.total_time_sec = max_elapsed;
    m.comm_time_sec = max_t[1];
    m.mpi_wait_sec = max_t[2];
    m.peak_rss_kb = static_cast<size_t>(max_rss);
    return m;
}

RunMetrics run_ditric_step2(const DistCSR &g, MPI_Comm comm) {

    RunMetrics m;

    const int p = g.num_ranks;

    double wait_sec = 0.0;
    double comm_sec = 0.0;

    // All ranks start together
    MPI_Barrier(comm);
    const double t0 = MPI_Wtime();

    const int64_t local_begin = g.vtx_dist[g.rank];
    const int64_t nlocal = g.local_n();

    // ------------------------------------------
    // STEP 1: Get degrees of remote vertices
    // ------------------------------------------

    DegreeInfo degrees = exchange_ghost_degrees(
        g,
        comm,
        m.bytes_sent,
        m.messages_sent,
        wait_sec,
        comm_sec
    );

    // Build degree-oriented outgoing adjacency
    ForwardAdj forward =
        build_forward_adjacency(g, degrees, true);

    uint64_t local_triangles = 0;
    uint64_t local_wedges = 0;

    // One outgoing communication buffer per destination
    std::vector<std::vector<int64_t>> outgoing(p);

    // ------------------------------------------
    // STEP 2: Surrogate Deduplication
    // ------------------------------------------

    for (int64_t li = 0; li < nlocal; ++li) {

        const auto &nv = forward[li];

        // Group remote target vertices by destination rank.
        // Each entry contains:
        // (target vertex, starting position in nv)

        std::vector<
            std::vector<std::pair<int64_t, int64_t>>
        > targets(p);

        // Examine outgoing neighbors
        for (size_t i = 0; i < nv.size(); ++i) {

            const int64_t u = nv[i];

            // Number of vertices after u
            const size_t k = nv.size() - i - 1;

            if (k == 0)
                continue;

            // Count candidate wedges only once
            local_wedges += k;

            // Find the owner of u
            const int owner = g.owner_of(u);

            if (owner == g.rank) {

                // ----------------------------------
                // LOCAL COUNTING
                // ----------------------------------

                const int64_t ui = u - local_begin;

                const int64_t *b =
                    g.adj.data() + g.row_ptr[ui];

                const int64_t *e =
                    g.adj.data() + g.row_ptr[ui + 1];

                // Check all vertices after u
                for (size_t j = i + 1; j < nv.size(); ++j) {

                    if (std::binary_search(b, e, nv[j])) {
                        ++local_triangles;
                    }
                }

            } else {

                // ----------------------------------
                // REMOTE COUNTING
                // ----------------------------------

                // Store u and the starting position
                // of its candidate suffix.
                //
                // Do not send nv here.
                // We will send nv only once per destination.

                targets[owner].push_back({
                    u,
                    static_cast<int64_t>(i + 1)
                });
            }
        }

        // ------------------------------------------
        // Create ONE packet per destination rank
        // ------------------------------------------

        for (int r = 0; r < p; ++r) {

            if (targets[r].empty())
                continue;

            auto &packet = outgoing[r];

            // Header 1: neighborhood size
            packet.push_back(
                static_cast<int64_t>(nv.size())
            );

            // Send complete outgoing neighborhood ONCE
            packet.insert(
                packet.end(),
                nv.begin(),
                nv.end()
            );

            // Header 2: number of remote targets
            packet.push_back(
                static_cast<int64_t>(targets[r].size())
            );

            // Send target vertex and suffix starting index
            for (const auto &entry : targets[r]) {

                packet.push_back(entry.first);
                packet.push_back(entry.second);
            }
        }
    }

    // ------------------------------------------
    // STEP 3: Prepare MPI communication
    // ------------------------------------------

    std::vector<int> send_counts(p, 0);
    std::vector<int> recv_counts(p, 0);

    std::vector<int> send_displs(p, 0);
    std::vector<int> recv_displs(p, 0);

    for (int r = 0; r < p; ++r) {

        send_counts[r] = checked_mpi_count(
            outgoing[r].size(),
            "Step 2 deduplicated packets"
        );
    }

    int send_total = build_displacements(
        send_counts,
        send_displs,
        "Step 2 send packets"
    );

    // Measure synchronization wait
    timed_barrier(comm, wait_sec);

    // Exchange packet sizes
    double tc = MPI_Wtime();

    MPI_Alltoall(
        send_counts.data(),
        1,
        MPI_INT,
        recv_counts.data(),
        1,
        MPI_INT,
        comm
    );

    comm_sec += MPI_Wtime() - tc;

    int recv_total = build_displacements(
        recv_counts,
        recv_displs,
        "Step 2 receive packets"
    );

    // ------------------------------------------
    // STEP 4: Pack outgoing messages
    // ------------------------------------------

    std::vector<int64_t> send_buffer(send_total);

    for (int r = 0; r < p; ++r) {

        std::copy(
            outgoing[r].begin(),
            outgoing[r].end(),
            send_buffer.begin() + send_displs[r]
        );
    }

    std::vector<int64_t> recv_buffer(recv_total);

    int64_t dummy = 0;

    // ------------------------------------------
    // STEP 5: Exchange deduplicated packets
    // ------------------------------------------

    tc = MPI_Wtime();

    MPI_Alltoallv(
        send_buffer.empty() ? &dummy : send_buffer.data(),
        send_counts.data(),
        send_displs.data(),
        MPI_INT64_T,

        recv_buffer.empty() ? &dummy : recv_buffer.data(),
        recv_counts.data(),
        recv_displs.data(),
        MPI_INT64_T,

        comm
    );

    comm_sec += MPI_Wtime() - tc;

    // Count outgoing communication bytes
    m.bytes_sent +=
        static_cast<uint64_t>(send_total) * sizeof(int64_t);

    for (int r = 0; r < p; ++r) {

        if (send_counts[r] > 0)
            ++m.messages_sent;
    }

    // ------------------------------------------
    // STEP 6: Receiver processes packets
    // ------------------------------------------

    for (int src = 0; src < p; ++src) {

        size_t pos = recv_displs[src];

        const size_t end =
            pos + recv_counts[src];

        while (pos < end) {

            // Read neighborhood size
            if (end - pos < 1)
                throw std::runtime_error(
                    "Missing Step 2 neighborhood header"
                );

            int64_t nv_size = recv_buffer[pos++];

            if (nv_size < 0 ||
                static_cast<uint64_t>(nv_size) > end - pos) {

                throw std::runtime_error(
                    "Invalid Step 2 neighborhood size"
                );
            }

            // Remember where the neighborhood starts
            const size_t nv_start = pos;

            // Move past neighborhood data
            pos += static_cast<size_t>(nv_size);

            if (pos >= end)
                throw std::runtime_error(
                    "Missing Step 2 target count"
                );

            // Read number of remote targets
            int64_t target_count = recv_buffer[pos++];

            if (target_count < 0 ||
                static_cast<uint64_t>(target_count) >
                    (end - pos) / 2) {

                throw std::runtime_error(
                    "Invalid Step 2 target count"
                );
            }

            // ----------------------------------
            // Process each target vertex
            // ----------------------------------

            for (int64_t t = 0; t < target_count; ++t) {

                if (end - pos < 2)
                    throw std::runtime_error(
                        "Incomplete Step 2 target"
                    );

                // Target vertex
                int64_t u = recv_buffer[pos++];

                // Where to start checking candidates
                int64_t start = recv_buffer[pos++];

                // Verify that u belongs to this rank
                int64_t ui = u - local_begin;

                if (ui < 0 || ui >= nlocal) {

                    throw std::runtime_error(
                        "Step 2 packet delivered to incorrect owner"
                    );
                }

                if (start < 0 || start > nv_size) {

                    throw std::runtime_error(
                        "Invalid Step 2 candidate starting index"
                    );
                }

                // Get local adjacency list of u
                const int64_t *b =
                    g.adj.data() + g.row_ptr[ui];

                const int64_t *e =
                    g.adj.data() + g.row_ptr[ui + 1];

                // Check the remaining outgoing neighbors
                for (int64_t j = start; j < nv_size; ++j) {

                    int64_t w = recv_buffer[nv_start + j];

                    // If edge (u,w) exists, triangle found
                    if (std::binary_search(b, e, w)) {

                        ++local_triangles;
                    }
                }
            }
        }
    }

    // ------------------------------------------
    // STEP 7: Combine results from all ranks
    // ------------------------------------------

    uint64_t global_triangles = 0;
    uint64_t global_wedges = 0;
    uint64_t global_bytes = 0;
    uint64_t global_messages = 0;

    MPI_Allreduce(
        &local_triangles,
        &global_triangles,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &local_wedges,
        &global_wedges,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &m.bytes_sent,
        &global_bytes,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &m.messages_sent,
        &global_messages,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    // ------------------------------------------
    // STEP 8: Calculate timing and memory metrics
    // ------------------------------------------

    const double local_elapsed =
        MPI_Wtime() - t0;

    double local_t[3] = {
        local_elapsed,
        comm_sec,
        wait_sec
    };

    double max_t[3] = {0.0, 0.0, 0.0};

    MPI_Allreduce(
        local_t,
        max_t,
        3,
        MPI_DOUBLE,
        MPI_MAX,
        comm
    );

    unsigned long long local_rss =
        static_cast<unsigned long long>(
            get_peak_rss_kb()
        );

    unsigned long long max_rss = 0;

    MPI_Allreduce(
        &local_rss,
        &max_rss,
        1,
        MPI_UNSIGNED_LONG_LONG,
        MPI_MAX,
        comm
    );

    // ------------------------------------------
    // STEP 9: Store globally reduced metrics
    // ------------------------------------------

    m.triangles = global_triangles;

    m.wedges_examined = global_wedges;

    m.bytes_sent = global_bytes;

    m.messages_sent = global_messages;

    m.total_time_sec = max_t[0];

    m.comm_time_sec = max_t[1];

    m.mpi_wait_sec = max_t[2];

    m.peak_rss_kb =
        static_cast<size_t>(max_rss);

    return m;
}


RunMetrics run_ditric_step3(
    const DistCSR &g,
    size_t max_buf_bytes,
    MPI_Comm comm
) {
    RunMetrics m;

    const int p = g.num_ranks;

    double wait_sec = 0.0;
    double comm_sec = 0.0;

    MPI_Barrier(comm);
    const double t0 = MPI_Wtime();

    const int64_t local_begin = g.vtx_dist[g.rank];
    const int64_t nlocal = g.local_n();

    // -----------------------------------------
    // STEP 1: Exchange ghost degrees
    // -----------------------------------------

    DegreeInfo degrees = exchange_ghost_degrees(
        g, comm,
        m.bytes_sent,
        m.messages_sent,
        wait_sec,
        comm_sec
    );

    // Build degree-oriented outgoing adjacency
    ForwardAdj forward =
        build_forward_adjacency(g, degrees, true);

    // -----------------------------------------
    // STEP 2: Configure memory budget
    // -----------------------------------------

    if (max_buf_bytes == 0)
        throw std::runtime_error(
            "Step 3 buffer budget cannot be zero"
        );

    // Reserve half the budget for sending
    // and half for receiving.
    //
    // Each rank can communicate with p ranks.

    const size_t denominator =
        2 * static_cast<size_t>(p) * sizeof(int64_t);

    if (max_buf_bytes < denominator)
        throw std::runtime_error(
            "Step 3 buffer budget is too small for MPI ranks"
        );

    size_t chunk_elems =
        max_buf_bytes / denominator;

    // Keep MPI counts and displacements safe.
    const size_t mpi_limit =
        static_cast<size_t>(INT_MAX) /
        static_cast<size_t>(p);

    chunk_elems = std::min(chunk_elems, mpi_limit);

    if (chunk_elems == 0)
        throw std::runtime_error(
            "Step 3 calculated an invalid chunk size"
        );

    // -----------------------------------------
    // STEP 3: Define receiver packet state
    // -----------------------------------------

    struct ReceiveState {

        // 0 = waiting for target count
        // 1 = reading target pairs
        // 2 = waiting for neighborhood size
        // 3 = processing neighborhood vertices

        int phase = 0;

        int64_t target_count = 0;
        int64_t targets_read = 0;

        int64_t pending_u = 0;

        int64_t nv_size = 0;
        int64_t nv_index = 0;

        std::vector<std::pair<int64_t, int64_t>> targets;

        void reset() {
            phase = 0;
            target_count = 0;
            targets_read = 0;
            pending_u = 0;
            nv_size = 0;
            nv_index = 0;
            targets.clear();
        }
    };

    std::vector<ReceiveState> states(p);

    uint64_t local_triangles = 0;
    uint64_t local_wedges = 0;

    // All ranks must process the same number
    // of vertex iterations.
    uint64_t local_vertex_count =
        static_cast<uint64_t>(nlocal);

    uint64_t max_vertex_count = 0;

    MPI_Allreduce(
        &local_vertex_count,
        &max_vertex_count,
        1,
        MPI_UINT64_T,
        MPI_MAX,
        comm
    );

    // -----------------------------------------
    // STEP 4: Process vertices one at a time
    // -----------------------------------------

    for (uint64_t li = 0;
         li < max_vertex_count;
         ++li) {

        std::vector<
            std::vector<std::pair<int64_t, int64_t>>
        > targets(p);

        const std::vector<int64_t> *nv_ptr = nullptr;

        if (li < static_cast<uint64_t>(nlocal)) {

            const auto &nv = forward[li];
            nv_ptr = &nv;

            // Identify remote targets
            for (size_t i = 0; i < nv.size(); ++i) {

                const int64_t u = nv[i];

                const size_t k =
                    nv.size() - i - 1;

                if (k == 0)
                    continue;

                local_wedges += k;

                const int owner = g.owner_of(u);

                if (owner == g.rank) {

                    // Local triangle counting
                    const int64_t ui =
                        u - local_begin;

                    const int64_t *b =
                        g.adj.data() + g.row_ptr[ui];

                    const int64_t *e =
                        g.adj.data() + g.row_ptr[ui + 1];

                    for (size_t j = i + 1;
                         j < nv.size();
                         ++j) {

                        if (std::binary_search(
                                b, e, nv[j])) {

                            ++local_triangles;
                        }
                    }

                } else {

                    // Store target and suffix start
                    targets[owner].push_back({
                        u,
                        static_cast<int64_t>(i + 1)
                    });
                }
            }
        }

        // -------------------------------------
        // STEP 5: Calculate packet sizes
        // -------------------------------------

        std::vector<uint64_t> packet_lengths(p, 0);

        uint64_t local_max_chunks = 0;

        for (int r = 0; r < p; ++r) {

            if (targets[r].empty())
                continue;

            const uint64_t target_count =
                static_cast<uint64_t>(targets[r].size());

            const uint64_t nv_size =
                static_cast<uint64_t>(nv_ptr->size());

            // Packet:
            // target_count
            // target pairs (u, start)
            // neighborhood size
            // neighborhood vertices

            const uint64_t packet_size =
                2 + 2 * target_count + nv_size;

            packet_lengths[r] = packet_size;

            const uint64_t chunks =
                (packet_size + chunk_elems - 1) /
                chunk_elems;

            local_max_chunks =
                std::max(local_max_chunks, chunks);
        }

        // All ranks agree on the number of
        // chunk rounds for this vertex.
        uint64_t global_max_chunks = 0;

        MPI_Allreduce(
            &local_max_chunks,
            &global_max_chunks,
            1,
            MPI_UINT64_T,
            MPI_MAX,
            comm
        );

        // -------------------------------------
        // STEP 6: Send bounded chunks
        // -------------------------------------

        for (uint64_t round = 0;
             round < global_max_chunks;
             ++round) {

            std::vector<int> send_counts(p, 0);
            std::vector<int> recv_counts(p, 0);

            std::vector<int> send_displs(p, 0);
            std::vector<int> recv_displs(p, 0);

            const uint64_t offset =
                round * chunk_elems;

            // Calculate this round's send sizes
            for (int r = 0; r < p; ++r) {

                if (offset >= packet_lengths[r])
                    continue;

                const uint64_t remaining =
                    packet_lengths[r] - offset;

                const uint64_t amount =
                    std::min<uint64_t>(
                        remaining,
                        chunk_elems
                    );

                send_counts[r] =
                    static_cast<int>(amount);
            }

            const int send_total =
                build_displacements(
                    send_counts,
                    send_displs,
                    "Step 3 send chunks"
                );

            // Exchange chunk sizes
            double tc = MPI_Wtime();

            MPI_Alltoall(
                send_counts.data(),
                1,
                MPI_INT,
                recv_counts.data(),
                1,
                MPI_INT,
                comm
            );

            comm_sec += MPI_Wtime() - tc;

            const int recv_total =
                build_displacements(
                    recv_counts,
                    recv_displs,
                    "Step 3 receive chunks"
                );

            // ---------------------------------
            // STEP 7: Build bounded send buffer
            // ---------------------------------

            std::vector<int64_t> send_buffer(send_total);

            for (int r = 0; r < p; ++r) {

                const int amount = send_counts[r];

                if (amount == 0)
                    continue;

                const auto &nv = *nv_ptr;
                const auto &group = targets[r];

                const uint64_t target_count =
                    static_cast<uint64_t>(group.size());

                const uint64_t header_position =
                    1 + 2 * target_count;

                for (int j = 0; j < amount; ++j) {

                    const uint64_t index =
                        offset + static_cast<uint64_t>(j);

                    int64_t value = 0;

                    if (index == 0) {

                        value =
                            static_cast<int64_t>(
                                target_count
                            );

                    } else if (index < header_position) {

                        const uint64_t pair_index =
                            (index - 1) / 2;

                        if ((index - 1) % 2 == 0) {

                            value = group[pair_index].first;

                        } else {

                            value = group[pair_index].second;
                        }

                    } else if (index == header_position) {

                        value =
                            static_cast<int64_t>(nv.size());

                    } else {

                        const uint64_t vertex_index =
                            index - header_position - 1;

                        value = nv[vertex_index];
                    }

                    send_buffer[
                        send_displs[r] + j
                    ] = value;
                }
            }

            // ---------------------------------
            // STEP 8: Exchange chunks
            // ---------------------------------

            std::vector<int64_t> recv_buffer(recv_total);

            int64_t dummy = 0;

            tc = MPI_Wtime();

            MPI_Alltoallv(
                send_buffer.empty()
                    ? &dummy : send_buffer.data(),

                send_counts.data(),
                send_displs.data(),
                MPI_INT64_T,

                recv_buffer.empty()
                    ? &dummy : recv_buffer.data(),

                recv_counts.data(),
                recv_displs.data(),
                MPI_INT64_T,

                comm
            );

            comm_sec += MPI_Wtime() - tc;

            // Record communication metrics
            m.bytes_sent +=
                static_cast<uint64_t>(send_total) *
                sizeof(int64_t);

            for (int r = 0; r < p; ++r) {

                if (send_counts[r] > 0)
                    ++m.messages_sent;
            }

            // ---------------------------------
            // STEP 9: Process received chunks
            // ---------------------------------

            for (int src = 0; src < p; ++src) {

                ReceiveState &state = states[src];

                const size_t begin =
                    recv_displs[src];

                const size_t end =
                    begin + recv_counts[src];

                for (size_t pos = begin;
                     pos < end;
                     ++pos) {

                    const int64_t value =
                        recv_buffer[pos];

                    // Phase 0: Read target count
                    if (state.phase == 0) {

                        if (value <= 0)
                            throw std::runtime_error(
                                "Invalid Step 3 target count"
                            );

                        state.target_count = value;

                        state.targets.clear();

                        state.targets.reserve(
                            static_cast<size_t>(value)
                        );

                        state.phase = 1;
                    }

                    // Phase 1: Read target pairs
                    else if (state.phase == 1) {

                        if (state.targets_read % 2 == 0) {

                            state.pending_u = value;

                        } else {

                            const int64_t u =
                                state.pending_u;

                            const int64_t start = value;

                            const int64_t ui =
                                u - local_begin;

                            if (ui < 0 || ui >= nlocal)
                                throw std::runtime_error(
                                    "Step 3 target belongs to another rank"
                                );

                            if (start < 0)
                                throw std::runtime_error(
                                    "Invalid Step 3 target offset"
                                );

                            state.targets.push_back({
                                u, start
                            });
                        }

                        ++state.targets_read;

                        if (state.targets_read ==
                            2 * state.target_count) {

                            state.phase = 2;
                        }
                    }

                    // Phase 2: Read neighborhood size
                    else if (state.phase == 2) {

                        if (value < 0)
                            throw std::runtime_error(
                                "Invalid Step 3 neighborhood size"
                            );

                        state.nv_size = value;
                        state.nv_index = 0;

                        for (const auto &target :
                             state.targets) {

                            if (target.second > state.nv_size)
                                throw std::runtime_error(
                                    "Step 3 target offset exceeds neighborhood"
                                );
                        }

                        if (state.nv_size == 0) {

                            state.reset();

                        } else {

                            state.phase = 3;
                        }
                    }

                    // Phase 3: Process neighborhood vertices
                    else if (state.phase == 3) {

                        const int64_t w = value;

                        for (const auto &target :
                             state.targets) {

                            const int64_t u = target.first;
                            const int64_t start = target.second;

                            if (state.nv_index < start)
                                continue;

                            const int64_t ui =
                                u - local_begin;

                            const int64_t *b =
                                g.adj.data() + g.row_ptr[ui];

                            const int64_t *e =
                                g.adj.data() + g.row_ptr[ui + 1];

                            if (std::binary_search(b, e, w))
                                ++local_triangles;
                        }

                        ++state.nv_index;

                        if (state.nv_index == state.nv_size) {

                            state.reset();
                        }
                    }
                }
            }
        }

        // Every packet for this vertex must be complete.
        for (int src = 0; src < p; ++src) {

            if (states[src].phase != 0)
                throw std::runtime_error(
                    "Incomplete Step 3 packet after chunk exchange"
                );
        }
    }

    // -----------------------------------------
    // STEP 10: Global triangle count and metrics
    // -----------------------------------------

    uint64_t global_triangles = 0;
    uint64_t global_wedges = 0;
    uint64_t global_bytes = 0;
    uint64_t global_messages = 0;

    MPI_Allreduce(
        &local_triangles,
        &global_triangles,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &local_wedges,
        &global_wedges,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &m.bytes_sent,
        &global_bytes,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    MPI_Allreduce(
        &m.messages_sent,
        &global_messages,
        1,
        MPI_UINT64_T,
        MPI_SUM,
        comm
    );

    // -----------------------------------------
    // STEP 11: Timing and memory
    // -----------------------------------------

    const double local_elapsed =
        MPI_Wtime() - t0;

    double local_times[3] = {
        local_elapsed,
        comm_sec,
        wait_sec
    };

    double max_times[3] = {0.0, 0.0, 0.0};

    MPI_Allreduce(
        local_times,
        max_times,
        3,
        MPI_DOUBLE,
        MPI_MAX,
        comm
    );

    unsigned long long local_rss =
        static_cast<unsigned long long>(
            get_peak_rss_kb()
        );

    unsigned long long max_rss = 0;

    MPI_Allreduce(
        &local_rss,
        &max_rss,
        1,
        MPI_UNSIGNED_LONG_LONG,
        MPI_MAX,
        comm
    );

    // -----------------------------------------
    // STEP 12: Return global metrics
    // -----------------------------------------

    m.triangles = global_triangles;
    m.wedges_examined = global_wedges;
    m.bytes_sent = global_bytes;
    m.messages_sent = global_messages;

    m.total_time_sec = max_times[0];
    m.comm_time_sec = max_times[1];
    m.mpi_wait_sec = max_times[2];

    m.peak_rss_kb =
        static_cast<size_t>(max_rss);

    return m;
}
