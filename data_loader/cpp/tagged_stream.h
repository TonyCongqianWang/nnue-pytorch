#pragma once

#include "training_data_loader_internal.h"
#include <chrono>
#include <random>

// One cyclic reader per tag, shared by the feature builders. A batch reserves
// counts before reading, so slow readers and rejected rows cannot change the mix.
class TaggedStream final : public training_data::BasicSfenInputStream {
    using Entry = binpack::TrainingDataEntry;

    struct Source {
        DataloaderSource config;
        FilterCounts counts;
        std::vector<std::string> paths;
        std::atomic<std::uint64_t> fill_ns{0};
        std::unique_ptr<BasicSfenInputStream> input;
    };

    std::vector<std::unique_ptr<Source>> sources;
    std::vector<double> weights;
    mutable std::mutex mutex;
    DataloaderDDPConfig ddp;
    DataloaderIOConfig io;
    nnue::UniquePositionCounter* counter;
    int builders;

    BasicSfenInputStream& reader(Source& source) {
        std::lock_guard lock(mutex);
        if (!source.input) {
            const auto& cfg = source.config;
            auto settings = io;
            settings.shuffle_buffer_entries = cfg.window;
            source.input = training_data::open_sfen_input_file_parallel(
              cfg.workers, source.paths, true, make_skip_predicate(cfg.skip, &cfg, &source.counts),
              counter, ddp.rank, ddp.world_size, settings, builders);
        }
        return *source.input;
    }

  public:
    TaggedStream(int file_count, const char* const* paths, int count,
                 const DataloaderSource* configs, DataloaderDDPConfig ddp,
                 DataloaderIOConfig io, nnue::UniquePositionCounter* counter, int builders) :
        ddp(ddp), io(io), counter(counter), builders(builders) {
        for (int i = 0; i < count; ++i) {
            const auto& cfg = configs[i];
            if (cfg.file_count <= 0 || cfg.file_count > file_count || cfg.workers < 1
                || !(cfg.random_reject >= 0 && cfg.random_reject < 1))
                throw std::invalid_argument("Invalid source configuration");
            auto& src = *sources.emplace_back(std::make_unique<Source>());
            src.config = cfg;
            src.paths.assign(paths, paths + cfg.file_count);
            paths += cfg.file_count;
            file_count -= cfg.file_count;
            weights.push_back(cfg.weight);
        }
        if (file_count)
            throw std::invalid_argument("Mismatched source file counts");
    }

    bool set_weights(const double* values, int n) {
        if (n != int(sources.size()))
            return false;
        std::lock_guard lock(mutex);
        weights.assign(values, values + n);
        return true;
    }

    void source_stats(std::uint64_t* out, int n) const {
        for (int i = 0; i < n && i < int(sources.size()); ++i)
        {
            const auto& src = *sources[i];
            out[4 * i]     = src.fill_ns.load(std::memory_order_relaxed);
            out[4 * i + 1] = src.counts.eligible.load(std::memory_order_relaxed);
            out[4 * i + 2] = src.counts.random_rejected.load(std::memory_order_relaxed);
            out[4 * i + 3] = src.counts.pc_rejected.load(std::memory_order_relaxed);
        }
    }

    std::size_t get_io_stats(DataloaderFileStats* out, std::size_t capacity) const override {
        std::lock_guard lock(mutex);
        std::size_t offset = 0;
        for (const auto& src : sources) {
            if (out && offset < capacity) {
                const auto n = std::min(capacity - offset, src->paths.size());
                if (src->input)
                    src->input->get_io_stats(out + offset, n);
                else
                    std::fill_n(out + offset, n, DataloaderFileStats{});
            }
            offset += src->paths.size();
        }
        return offset;
    }

    bool eof() const override { return false; }
    std::optional<Entry> next() override {
        std::vector<Entry> v;
        fill_threadsafe(v, 1);
        return v.front();
    }

    void fill_threadsafe(std::vector<Entry>& entries, std::size_t n) override {
        static thread_local std::mt19937_64 rng(std::random_device{}());
        std::vector<double> cumulative;
        {
            std::lock_guard lock(mutex);
            cumulative = weights;
        }
        // Suffix sums keep the last nonzero source exact even with trailing zeros.
        for (std::size_t i = cumulative.size() - 1; i > 0; --i)
            cumulative[i - 1] += cumulative[i];
        const auto first = entries.size();
        int remaining = int(n);
        for (std::size_t i = 0; remaining && i < sources.size(); ++i) {
            const double tail = i + 1 < cumulative.size() ? cumulative[i + 1] : 0;
            if (tail == cumulative[i])
                continue;
            const int count = tail == 0 ? remaining :
                std::binomial_distribution<int>(remaining, 1 - tail / cumulative[i])(rng);
            if (!count)
                continue;
            remaining -= count;
            auto& src = *sources[i];
            const auto start = std::chrono::steady_clock::now();
            const auto offset = entries.size();
            reader(src).fill_threadsafe(entries, count);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            src.fill_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
                                  std::memory_order_relaxed);
            for (std::size_t j = offset; j < entries.size(); ++j) {
                entries[j].source_id = static_cast<std::int16_t>(i);
                entries[j].has_outcome = src.config.has_outcome;
            }
        }
        std::shuffle(entries.begin() + first, entries.end(), rng);
    }
};
