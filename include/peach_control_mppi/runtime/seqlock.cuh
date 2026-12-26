// =================================================================================================
// seqlock.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains a sequence lock for one writer and one reader that never wait for each other.
//
// =================================================================================================

#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>


namespace peach::control::mppi::runtime {

    /**
     * @brief Lock for sequence of one writer and one reader that never wait for each other.
     * 
     * @details
     * The data are 32-bit words and the user packs its values into them.
     * The version is odd while the writer writes.
     * A reader that overlaps a write sees an odd version or a changed version and drops what it read.
     * There is no allocation, no lock, and no waiting in a traditional sense.
     */
    class Seqlock {
    public:

        explicit Seqlock(std::size_t words) : words_(words) {}


        /**
         * @brief Returns the number of words.
         * 
         * @return Number of 32-bit words.
         */
        std::size_t words(
        ) const
        {
            return words_.size();
        }


        /**
         * @brief Starts a write.
         * 
         * @return Token that `end_write` needs.
         */
        std::uint64_t begin_write(
        )
        {
            const std::uint64_t v = version_.load(std::memory_order_relaxed);

            version_.store(v + 1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);

            return v;
        }


        /**
         * @brief Writes one word.
         * 
         * @param i Index of the word.
         * @param word Value.
         */
        void store(
            std::size_t i,
            std::uint32_t word
        )
        {
            words_[i].store(word, std::memory_order_relaxed);
        }


        /**
         * @brief Writes a float into one word.
         * 
         * @param i Index of the word.
         * @param x Value.
         */
        void store(
            std::size_t i,
            float x
        )
        {
            store(i, std::bit_cast<std::uint32_t>(x));
        }


        /**
         * @brief Writes a double into the two words `i` and `i + 1`.
         * 
         * @param i Index of the first word.
         * @param x Value.
         */
        void store(
            std::size_t i,
            double x
        )
        {
            const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);

            store(i, static_cast<std::uint32_t>(bits));
            store(i + 1, static_cast<std::uint32_t>(bits >> 32));
        }


        /**
         * @brief Ends a write.
         * 
         * @param token Token from `begin_write`.
         */
        void end_write(
            std::uint64_t token
        )
        {
            version_.store(token + 2, std::memory_order_release);
        }


        /**
         * @brief Starts a read.
         * 
         * @param seen Version that the reader already has.
         * @param[out] version Version that `validate` needs.
         * 
         * @return False if there is nothing newer than `seen` or if the writer is writing.
         */
        bool begin_read(
            std::uint64_t seen,
            std::uint64_t& version
        ) const
        {
            version = version_.load(std::memory_order_acquire);

            return version != seen && version % 2 == 0;
        }


        /**
         * @brief Reads one word.
         * 
         * @param i Index of the word.
         * 
         * @return Value.
         */
        std::uint32_t load_word(
            std::size_t i
        ) const
        {
            return words_[i].load(std::memory_order_relaxed);
        }


        /**
         * @brief Reads a float from one word.
         * 
         * @param i Index of the word.
         * 
         * @return Value.
         */
        float load_float(
            std::size_t i
        ) const
        {
            return std::bit_cast<float>(load_word(i));
        }


        /**
         * @brief Reads a double from two words `i` and `i + 1`.
         * 
         * @param i Index of the first word.
         * 
         * @return Value.
         */
        double load_double(
            std::size_t i
        ) const
        {
            const std::uint64_t low = load_word(i);
            const std::uint64_t high = load_word(i + 1);

            return std::bit_cast<double>(low | (high << 32));
        }


        /**
         * @brief Tells if no write has started since `begin_read`.
         * 
         * @param version Version from `begin_read`.
         * 
         * @return True if what the reader loaded is complete.
         */
        bool validate(
            std::uint64_t version
        ) const
        {
            std::atomic_thread_fence(std::memory_order_acquire);

            return version_.load(std::memory_order_relaxed) == version;
        }

    private:

        std::atomic<std::uint64_t> version_{0};
        std::vector<std::atomic<std::uint32_t>> words_;
    };

} // namespace peach::control::mppi::runtime
