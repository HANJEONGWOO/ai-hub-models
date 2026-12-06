// SPDX-License-Identifier: BSD-3-Clause
// Isolated AR128 HTP attention on identical, frozen Q/K/V. CPU duties are I/O,
// right-aligned cache assembly and double-precision output-error accumulation.
#include "numeric.h"
#include "qnn_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t ar = 128, cl = 1024, dim = 128, kvHeads = 8;
using tqrun::TensorMeta;

struct Buffers {
  struct Entry {
    const TensorMeta *meta;
    std::vector<uint16_t> data;
  };
  std::map<std::string, Entry> named;
  std::vector<Qnn_Tensor_t> tensors;
  explicit Buffers(const std::vector<TensorMeta> &metadata) {
    for (const auto &m : metadata) {
      auto t = m.prototype;
      if (m.elementBytes() != 2 || (m.name != "attention_mask" &&
#ifdef GROUP_ATTENTION_RAW_QUERY
                                    m.name.rfind("qraw", 0) != 0 &&
#endif
                                    m.dataType != QNN_DATATYPE_FLOAT_16))
        throw std::runtime_error("unexpected native I/O precision: " + m.name);
      auto &e = named[m.name];
      e.meta = &m;
      e.data.resize(m.numElements());
      t.v1.name = m.name.c_str();
      t.v1.dimensions = const_cast<uint32_t *>(m.dims.data());
      t.v1.memType = QNN_TENSORMEMTYPE_RAW;
      t.v1.clientBuf = {e.data.data(), static_cast<uint32_t>(m.bytes())};
      tensors.push_back(t);
    }
  }
  std::vector<uint16_t> &operator[](const std::string &n) {
    return named.at(n).data;
  }
};

void readTensor(std::ifstream &in, std::vector<uint16_t> &values) {
  in.read(reinterpret_cast<char *>(values.data()), values.size() * 2);
  if (!in)
    throw std::runtime_error("incomplete Q/K/V payload");
}

void slice(const std::vector<uint16_t> &src, std::vector<uint16_t> &dst,
           size_t start) {
  size_t heads = dst.size() / (ar * dim);
  if (src.size() != heads * cl * dim)
    throw std::runtime_error("Q/K/V shape mismatch");
  for (size_t h = 0; h < heads; ++h)
    std::copy_n(src.data() + (h * cl + start) * dim, ar * dim,
                dst.data() + h * ar * dim);
}

void append(std::vector<uint16_t> &window,
            const std::vector<uint16_t> &current) {
  if (window.size() != kvHeads * cl * dim ||
      current.size() != kvHeads * ar * dim)
    throw std::runtime_error("cache/graph dimension mismatch");
  for (size_t h = 0; h < kvHeads; ++h) {
    auto *begin = window.data() + h * cl * dim;
    std::memmove(begin, begin + ar * dim, (cl - ar) * dim * sizeof(uint16_t));
    std::copy_n(current.data() + h * ar * dim, ar * dim,
                begin + (cl - ar) * dim);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
#ifdef GROUP_ATTENTION_ARCHIVE_CONTROL
    if (argc != 7)
      throw std::runtime_error("archived FP16 output file required");
    std::ifstream archived(argv[6], std::ios::binary);
#else
    if (argc != 6)
      throw std::runtime_error(
          "usage: group-probe codec.bin layer.bin graph input.bin documents");
#endif
    tqrun::QnnRuntime runtime("libQnnHtp.so", "libQnnSystem.so");
    runtime.registerOpPackage("libTurboQuantNative.so",
                              "TurboQuantInterfaceProvider");
    runtime.setBurstPower();
    tqrun::ContextBinary codec(runtime, argv[1], {"codec"}),
        attention(runtime, argv[2], {argv[3]});
    auto &cg = codec.graph("codec");
    auto &ag = attention.graph(argv[3]);
    Buffers cin(cg.inputs), cout(cg.outputs), ain(ag.inputs), aout(ag.outputs);
    auto &mask = ain.named.at("attention_mask");
    uint16_t visible = 0, hidden = 0;
    tqrun::encodeScalar(*mask.meta, 0, reinterpret_cast<uint8_t *>(&visible));
    tqrun::encodeScalar(*mask.meta, -100, reinterpret_cast<uint8_t *>(&hidden));
#ifdef GROUP_ATTENTION_RAW_QUERY
    const auto heads = aout["ref"].size() / (ar * dim);
    if (cin.named.count("q") || !ain.named.count("qraw0"))
      throw std::runtime_error("missing per-head Q grid");
    std::vector<float> rawQ(heads * cl * dim);
#else
    const auto heads = cin["q"].size() / (ar * dim);
#endif
    if (mask.data.size() != ar * cl || (heads != 16 && heads != 32))
      throw std::runtime_error("invalid graph ABI");
    std::ifstream input(argv[4], std::ios::binary);
    if (!input)
      throw std::runtime_error("missing Q/K/V input file");
    const auto total = std::stoi(argv[5]);
    const std::vector<std::string> states = {"e42", "e44", "e82", "e84"};
    std::vector<uint16_t> q(heads * cl * dim), k(kvHeads * cl * dim),
        v(kvHeads * cl * dim);
    for (int doc = 0; doc < total; ++doc) {
#ifdef GROUP_ATTENTION_RAW_QUERY
      input.read(reinterpret_cast<char *>(rawQ.data()),
                 rawQ.size() * sizeof(float));
      if (!input)
        throw std::runtime_error("incomplete raw Q payload");
#else
      readTensor(input, q);
#endif
      readTensor(input, k);
      readTensor(input, v);
#ifdef GROUP_ATTENTION_ARCHIVE_CONTROL
      std::vector<uint16_t> recorded(heads * cl * dim);
      readTensor(archived, recorded);
      double controlError = 0, controlEnergy = 0, controlMax = 0;
#endif
      double energy = 0;
      std::array<double, 4> error{};
      for (const auto &id : {"kref", "k4", "k8", "vref", "v2", "v4"})
        std::fill(ain[id].begin(), ain[id].end(), uint16_t(0));
      for (size_t start = 0; start < cl; start += ar) {
#ifdef GROUP_ATTENTION_RAW_QUERY
        for (size_t h = 0; h < heads; ++h) {
          auto &e = ain.named.at("qraw" + std::to_string(h));
          if (e.meta->dataType != QNN_DATATYPE_UFIXED_POINT_16 ||
              e.data.size() != ar * dim)
            throw std::runtime_error("raw Q lost the calibrated UFXP16 grid");
          // The input is the captured dequantized grid value. Restore its
          // original integer code, avoiding any FP16 conversion ahead of the
          // hardware Div.
          const float *src = rawQ.data() + (h * cl + start) * dim;
          for (size_t j = 0; j < ar * dim; ++j)
            tqrun::encodeScalar(*e.meta, src[j],
                                reinterpret_cast<uint8_t *>(e.data.data() + j));
        }
#else
        slice(q, cin["q"], start);
#endif
        slice(k, cin["key"], start);
        slice(v, cin["value"], start);
        runtime.execute(cg, cin.tensors, cout.tensors);
#ifndef GROUP_ATTENTION_RAW_QUERY
        std::copy(cin["q"].begin(), cin["q"].end(), ain["q"].begin());
        std::copy(cout["qr"].begin(), cout["qr"].end(), ain["qr"].begin());
#endif
        append(ain["kref"],
               cout.named.count("kref") ? cout["kref"] : cin["key"]);
        append(ain["vref"], cin["value"]);
        for (const auto &id : {"k4", "k8", "v2", "v4"})
          append(ain[id], cout[id]);
        const auto pad = cl - start - ar;
        for (size_t row = 0; row < ar; ++row) {
          auto it = mask.data.begin() + row * cl;
          std::fill_n(it, pad, hidden);
          std::fill(it + pad, it + cl - ar + row + 1, visible);
          std::fill(it + cl - ar + row + 1, it + cl, hidden);
        }
        runtime.execute(ag, ain.tensors, aout.tensors);
        if (std::string(argv[3]) == "layer_00" && doc == 0 &&
            start + ar == cl) {
          for (const auto &state : {"ref", "e42", "e44", "e82", "e84"}) {
            std::cout << "VECTOR " << state;
            const auto &out = aout[state];
            for (size_t j = 0; j < dim; ++j)
              std::cout << " " << std::setprecision(9)
                        << tqrun::halfToFloat(out[(ar - 1) * dim + j]);
            std::cout << std::endl;
          }
        }
        const auto &r = aout["ref"];
        std::array<const uint16_t *, 4> quant;
        for (size_t s = 0; s < 4; ++s)
          quant[s] = aout[states[s]].data();
        for (size_t i = 0; i < r.size(); ++i) {
          double ref = tqrun::halfToFloat(r[i]);
          energy += ref * ref;
#ifdef GROUP_ATTENTION_ARCHIVE_CONTROL
          size_t recordedIndex =
              (i / (ar * dim) * cl + start) * dim + i % (ar * dim);
          double target = tqrun::halfToFloat(recorded[recordedIndex]);
          controlError += (target - ref) * (target - ref);
          controlEnergy += target * target;
          controlMax = std::max(controlMax, std::abs(target - ref));
#endif
          for (size_t s = 0; s < 4; ++s) {
            double diff = tqrun::halfToFloat(quant[s][i]) - ref;
            error[s] += diff * diff;
          }
        }
      }
#ifdef GROUP_ATTENTION_ARCHIVE_CONTROL
      std::cout << std::setprecision(17) << "CONTROL " << controlError << " "
                << controlEnergy << " " << controlMax << std::endl;
#endif
      if (!(energy > 0 && std::isfinite(energy)) ||
          !std::all_of(error.begin(), error.end(),
                       [](double x) { return std::isfinite(x) && x >= 0; }))
        throw std::runtime_error("HTP returned nonfinite attention");
      std::cout << std::setprecision(17) << "ATTN " << doc << " "
                << heads * cl * dim << " " << energy;
      for (auto x : error)
        std::cout << " " << x;
      std::cout << std::endl;
    }
    if (input.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("trailing input data");
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
  return 0;
}
