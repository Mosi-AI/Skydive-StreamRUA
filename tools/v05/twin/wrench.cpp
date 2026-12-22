// SAPIEN 3.0.0b1 exposes incoming joint wrenches in its public C++ SDK
// only. Read existing PhysX state, without modifying the solver or scene.
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sapien/physx/articulation.h>

namespace py = pybind11;
using Arm = sapien::physx::PhysxArticulation;

namespace {
py::dict readWrenches(Arm &arm, const std::vector<unsigned> &indices) {
    auto *art = arm.getPxArticulation();
    if (!art->getScene())
        throw std::runtime_error("Articulation outside CPU scene");
    std::vector<physx::PxArticulationLink *> links(art->getNbLinks());
    art->getLinks(links.data(), links.size());

    // Use caller-owned storage for the one requested field. Avoid creating a
    // complete dynamics cache or borrowing the scene's mutable cache.
    physx::PxArticulationCache sample;
    std::vector<physx::PxSpatialForce> incoming(links.size());
    for (auto &w : incoming)
        w.force.x = std::numeric_limits<float>::quiet_NaN();
    sample.linkIncomingJointForce = incoming.data();
    art->copyInternalStateToCache(
        sample, physx::PxArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE);

    py::dict result;
    for (auto *link : links) {
        auto index = link->getLinkIndex();
        if (std::find(indices.begin(), indices.end(), index) == indices.end())
            continue;
        auto *joint = link->getInboundJoint();
        auto w = incoming.at(index);
        if (!joint || !w.force.isFinite() || !w.torque.isFinite())
            throw std::runtime_error("Missing incoming joint wrench");
        // PhysX reports this force in child joint coordinates, with the
        // torque taken about the joint. Acceleration is world-frame at COM.
        auto q = link->getGlobalPose().q * joint->getChildPose().q;
        auto force = q.rotate(w.force);
        auto torque = q.rotate(w.torque);
        auto a = art->getLinkAcceleration(index).linear;
        result[py::int_(index)] = py::make_tuple(
            force.x, force.y, force.z, torque.x, torque.y, torque.z, a.x, a.y, a.z);
    }
    if (result.size() != indices.size())
        throw std::runtime_error("Missing or duplicate pad link");
    return result;
}
} // namespace

PYBIND11_MODULE(_streamrua_wrench, module) {
    module.def("read", &readWrenches);
}
