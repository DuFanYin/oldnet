// matvec: Q4_0 matrix-vector products in a loop, the shape of LLM decode work.
//
// The weights are ggml-style Q4_0 blocks (32 weights, an fp16 scale and 16 bytes
// of nibbles); the vector is Q8_0. Each pass multiplies the whole matrix by the
// vector, so the working set is the matrix: pick it below or above L3 with --mb.
// Prints one JSON line: weight bytes processed per second and passes per second.
//
// usage: matvec --mb <weight MB> [--cols 4096] [--start <ns>] [--dur <s>]
#include "emulator/measure/probes/common.h"
#include <math.h>

#define QK 32
#ifdef __AVX2__
#define KERNEL "avx2"
#else
#define KERNEL "scalar"
#endif

struct blk_q4 {
	uint16_t d;          // fp16 scale
	uint8_t qs[QK / 2];  // low nibbles: weights 0-15, high nibbles: 16-31
};

struct blk_q8 {
	float d;
	int8_t qs[QK];
};

static float f16[65536];

static float half_to_float(uint16_t h)
{
	int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
	float v = e == 0 ? ldexpf(m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf(m + 1024, e - 25);

	return s ? -v : v;
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint64_t next_rand(void)
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return rng;
}

#ifdef __AVX2__
#include <immintrin.h>

// The same dot product with AVX2, as ggml does it for q4_0 x q8_0: real engines
// run at memory speed, and a slow scalar kernel would hide what L3 and memory do.
static float row_dot(const struct blk_q4 *w, const struct blk_q8 *x, int nb)
{
	__m256 acc = _mm256_setzero_ps();
	const __m256i low4 = _mm256_set1_epi8(0x0f), eight = _mm256_set1_epi8(8), ones = _mm256_set1_epi16(1);

	for (int b = 0; b < nb; b++) {
		__m128i q = _mm_loadu_si128((const __m128i *)w[b].qs);
		__m256i qw = _mm256_insertf128_si256(_mm256_castsi128_si256(q), _mm_srli_epi16(q, 4), 1);
		qw = _mm256_sub_epi8(_mm256_and_si256(qw, low4), eight);  // -8 .. 7
		__m256i qx = _mm256_loadu_si256((const __m256i *)x[b].qs);
		// maddubs needs one unsigned operand: |w| times x with w's sign moved onto x
		__m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qx, qw));
		__m256 p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones));
		acc = _mm256_fmadd_ps(_mm256_set1_ps(f16[w[b].d] * x[b].d), p, acc);
	}
	__m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
	s = _mm_add_ps(s, _mm_movehl_ps(s, s));
	s = _mm_add_ss(s, _mm_movehdup_ps(s));
	return _mm_cvtss_f32(s);
}
#else
static float row_dot(const struct blk_q4 *w, const struct blk_q8 *x, int nb)
{
	float acc = 0;

	for (int b = 0; b < nb; b++) {
		int s = 0;

		for (int j = 0; j < QK / 2; j++)
			s += ((w[b].qs[j] & 15) - 8) * x[b].qs[j] + ((w[b].qs[j] >> 4) - 8) * x[b].qs[j + QK / 2];
		acc += f16[w[b].d] * x[b].d * s;
	}
	return acc;
}
#endif

int main(int argc, char **argv)
{
	static const struct option opts[] = { { "mb", required_argument, 0, 'm' },
		{ "cols", required_argument, 0, 'c' }, TIMING_OPTS, { 0 } };
	struct timing t = { .dur = 5000000000ull };
	double mb = 0;
	long cols = 4096;
	int c;

	while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
		if (timing_opt(&t, c, optarg))
			continue;
		switch (c) {
		case 'm':
			mb = strtod(optarg, NULL);
			break;
		case 'c':
			cols = strtol(optarg, NULL, 10);
			break;
		default:
			fprintf(stderr, "usage: matvec --mb MB [--cols N] [--start NS] [--dur S]\n");
			return 2;
		}
	}
	if (mb <= 0 || cols < QK || cols % QK) {
		fprintf(stderr, "matvec: --mb must be positive and --cols a multiple of %d\n", QK);
		return 2;
	}

	int nb = cols / QK;
	size_t row_bytes = nb * sizeof(struct blk_q4);
	long rows = (long)(mb * (1 << 20) / row_bytes);
	if (rows < 1)
		rows = 1;

	for (int i = 0; i < 65536; i++)
		f16[i] = half_to_float(i);
	struct blk_q4 *w = aligned_alloc(64, ((rows * row_bytes + 63) / 64) * 64);
	struct blk_q8 *x = malloc(nb * sizeof(*x));
	float *y = malloc(rows * sizeof(*y));
	if (!w || !x || !y)
		die("alloc");
	for (long i = 0; i < rows * nb; i++) {
		w[i].d = (uint16_t)(0x2c00 + next_rand() % 0x0c00);  // scales around 2^-4 .. 2^-1
		for (int j = 0; j < QK / 2; j++)
			w[i].qs[j] = (uint8_t)next_rand();
	}
	for (int b = 0; b < nb; b++) {
		x[b].d = 0.01f;
		for (int j = 0; j < QK; j++)
			x[b].qs[j] = (int8_t)(next_rand() % 255 - 127);  // -127 .. 127, as Q8_0 quantizes
	}

	timing_wait(&t);
	uint64_t end = t.start + t.dur, now;
	long done = 0, r = 0;
	do {
		for (int k = 0; k < 64; k++) {  // check the clock every 64 rows
			y[r] = row_dot(w + r * nb, x, nb);
			if (++r == rows)
				r = 0;
		}
		done += 64;
		now = mono_ns();
	} while (now < end);

	double secs = (now - t.start) / 1e9, sink = 0;
	for (long i = 0; i < rows; i++)
		sink += y[i];
	printf("{\"kernel\": \"%s\", \"mb\": %.3f, \"rows\": %ld, \"cols\": %ld, \"secs\": %.4f, \"weight_gbs\": %.4f, "
	       "\"passes_per_s\": %.3f, \"late_us\": %ld, \"sink\": %g}\n",
		KERNEL, rows * row_bytes / 1048576.0, rows, cols, secs, done * row_bytes / secs / 1e9,
		done / (double)rows / secs, t.late_us, sink);
	return 0;
}
