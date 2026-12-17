#ifdef BENCHMARK
#include "info.hpp"
#include <chrono>
// Benchmark set-up: D2Q9, NX x NY periodic, Taylor-Green start.
// Env: F6_NX, F6_NY, F6_SECONDS (timed window). Prints epoch-ms markers so the
// power log of nvidia-smi can be cut to the timed window.
static ulong f6_now_ms() { return (ulong)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
void main_setup() {
	const uint NX = getenv("F6_NX") ? (uint)atoi(getenv("F6_NX")) : 1024u;
	const uint NY = getenv("F6_NY") ? (uint)atoi(getenv("F6_NY")) : 1024u;
	const double secs = getenv("F6_SECONDS") ? atof(getenv("F6_SECONDS")) : 20.0;
	LBM lbm(NX, NY, 1u, 0.01f);
	parallel_for(lbm.get_N(), [&](ulong n) { uint x=0u, y=0u, z=0u; lbm.coordinates(n, x, y, z);
		const float A = 0.05f, fx = (float)x+0.5f, fy = (float)y+0.5f;
		lbm.u.x[n] =  A*cosf(2.0f*pif*fx/(float)NX)*sinf(2.0f*pif*fy/(float)NY);
		lbm.u.y[n] = -A*sinf(2.0f*pif*fx/(float)NX)*cosf(2.0f*pif*fy/(float)NY);
		lbm.rho[n] = 1.0f-sq(A)*3.0f/4.0f*(cosf(4.0f*pif*fx/(float)NX)+cosf(4.0f*pif*fy/(float)NY));
	});
	lbm.run(0u);
	lbm.run(200u); // warm up
	ulong steps = 100u; // calibrate a chunk of about 0.2 s
	for(;;) { const ulong t0 = f6_now_ms(); lbm.run(steps); const ulong dt = f6_now_ms()-t0; if(dt >= 200u) break; steps *= 2u; }
	const ulong T0 = f6_now_ms(); ulong done = 0u;
	while((double)(f6_now_ms()-T0) < secs*1000.0) { lbm.run(steps); done += steps; }
	const ulong T1 = f6_now_ms();
	const double mlups = (double)lbm.get_N()*(double)done/((double)(T1-T0)*1E3);
	println("F6 NX="+to_string(NX)+" NY="+to_string(NY)+" steps="+to_string(done)+" T0="+to_string(T0)+" T1="+to_string(T1)+" MLUPS="+to_string(mlups, 1u));
}
#endif // BENCHMARK
