// reference_plant_ffi.cpp -- the test-only reference plant's C entry point (docs/specs/step4_mujoco_flight.md §5.2),
// so Python flies MuJoCo against this very code. Never part of libexosuit_native; nothing throws across it.
//   create(params) -> handle or null; reset(handle, state); step(handle, setpoints); state(handle, out); destroy.
// The state crosses as exosuit_suit_state: position_m is the centre of mass (world), angular_velocity_rps body
// rates, thrusters world-frame levers, neutral axes and measured thrust, inertia_kgm2 about the CoM, world.
#include "exosuit/allocation_geometry.hpp"
#include "exosuit/ffi.h"
#include "reference_plant.hpp"

#include <cstddef>
#include <memory>
#include <new>

namespace {

using exosuit::Mat3;
using exosuit::Vec3;
using exosuit::test::RigidPlant;

struct Handle {
    RigidPlant plant;
    double control_dt_s = 0.0;
    std::uint64_t substeps = 0;
};

Mat3 body_matrix(const exosuit_inertia &j) noexcept {
    return {.col = {Vec3{.x = j.xx, .y = j.xy, .z = j.xz}, Vec3{.x = j.xy, .y = j.yy, .z = j.yz},
                    Vec3{.x = j.xz, .y = j.yz, .z = j.zz},},};
}

exosuit_inertia upper(const Mat3 &j) noexcept {
    return {.xx = j.col[0].x, .yy = j.col[1].y, .zz = j.col[2].z, .xy = j.col[1].x, .xz = j.col[2].x, .yz = j.col[2].y};
}

void load(Handle &h, const exosuit_reference_plant_params &p) noexcept {
    RigidPlant &r = h.plant;
    r.actuators = p.ideal_actuators ? exosuit::test::Actuators::kIdeal : exosuit::test::Actuators::kLagged;
    r.mass_kg = p.mass_kg;
    r.gravity_m_s2 = p.gravity_m_s2;
    r.inertia = body_matrix(p.body_inertia_kgm2);
    r.inertia_inv = exosuit::test::inverse(r.inertia);
    r.ratings = p.thrusters;
    for (std::size_t i = 0; i < exosuit::test::kPlantSlots; ++i) {
        r.lever[i] = exosuit::slot_state(p.thrusters, i).lever_m;
        r.nozzle[i] = exosuit::slot_state(p.thrusters, i).neutral_axis;
    }
    h.control_dt_s = p.control_dt_s;
    h.substeps = p.substeps;
}

}  // namespace

extern "C" {

EXOSUIT_API void *exosuit_reference_plant_create(const exosuit_reference_plant_params *params) noexcept {
    if (params == nullptr || params->substeps == 0U || !(params->control_dt_s > 0.0)) {
        return nullptr;
    }
    auto h = std::unique_ptr<Handle>(new (std::nothrow) Handle{});  // NOLINT(cppcoreguidelines-owning-memory)
    if (!h) {
        return nullptr;
    }
    load(*h, *params);
    return h.release();
}

EXOSUIT_API void exosuit_reference_plant_destroy(void *handle) noexcept {
    std::unique_ptr<Handle>{static_cast<Handle *>(handle)}.reset();
}

// Position (the CoM), velocity, attitude and body rates from `s`; each slot's thrust and body nozzle from its
// world measured thrust (a slot making none points along its neutral axis).
EXOSUIT_API void exosuit_reference_plant_reset(void *handle, const exosuit_suit_state *s) noexcept {
    RigidPlant &r = static_cast<Handle *>(handle)->plant;
    r.x = s->position_m;
    r.v = s->velocity_mps;
    r.q = s->attitude;
    r.w = s->angular_velocity_rps;
    const Mat3 rot = exosuit::rotation_of(r.q);
    for (std::size_t i = 0; i < exosuit::test::kPlantSlots; ++i) {
        const Vec3 made = exosuit::apply_t(rot, exosuit::slot_state(s->thrusters, i).measured_thrust_n);
        r.thrust[i] = exosuit::norm(made);
        r.nozzle[i] = r.thrust[i] > 0.0 ? made * (1.0 / r.thrust[i]) : exosuit::slot_state(r.ratings, i).neutral_axis;
    }
}

EXOSUIT_API void exosuit_reference_plant_step(void *handle, const exosuit_thruster_setpoints *applied) noexcept {
    Handle &h = *static_cast<Handle *>(handle);
    exosuit::test::fly_tick(h.plant, *applied, h.control_dt_s, h.substeps, [](RigidPlant &) {});
}

EXOSUIT_API void exosuit_reference_plant_state(const void *handle, exosuit_suit_state *out) noexcept {
    const RigidPlant &r = static_cast<const Handle *>(handle)->plant;
    const Mat3 rot = exosuit::rotation_of(r.q);
    *out = exosuit_suit_state{};
    out->position_m = r.x;
    out->velocity_mps = r.v;
    out->attitude = r.q;
    out->angular_velocity_rps = r.w;
    out->thrusters = r.ratings;
    for (std::size_t i = 0; i < exosuit::test::kPlantSlots; ++i) {
        exosuit_thruster_state &t = exosuit::slot_state(out->thrusters, i);
        t.lever_m = exosuit::apply(rot, r.lever[i]);
        t.neutral_axis = exosuit::apply(rot, exosuit::slot_state(r.ratings, i).neutral_axis);
        t.measured_thrust_n = exosuit::apply(rot, r.nozzle[i]) * r.thrust[i];
        t.healthy = !r.dead[i];
    }
    out->inertia_kgm2 = upper(exosuit::compose(rot, exosuit::compose(r.inertia, exosuit::transpose(rot))));
}

}  // extern "C"
