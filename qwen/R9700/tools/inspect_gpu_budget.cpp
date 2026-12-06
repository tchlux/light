#include "light_kv_control.h"

#include <iomanip>
#include <iostream>
#include <sstream>

int main() {
    int device = -1;
    hipDeviceProp_t properties{};
    hipError_t error = hipGetDevice(&device);
    if (error == hipSuccess) error = hipGetDeviceProperties(&properties, device);
    light_gpu_budget budget{};
    const light_status status = light_sample_gpu_budget(budget);
    nlohmann::json output = light_budget_json(budget);
    output["scope"] = "Current process on selected HIP device; no model load or explicit device-memory allocation";
    output["query_status"] = light_status_string(status);
    output["hip_valid"] = bool(budget.hip.valid);
    output["node_index"] = budget.node_index;
    output["verified_node_count"] = budget.verified_node_count;
    output["inferred_node_mask"] = bool(budget.inferred_node_mask);
    output["identity_error"] = static_cast<int32_t>(error);
    output["hip_device"] = device;
    if (error == hipSuccess) {
        std::ostringstream luid;
        luid << std::hex << std::setfill('0');
        for (unsigned char byte : properties.luid) luid << std::setw(2) << unsigned(byte);
        output["hip_name"] = properties.name;
        output["hip_luid_bytes"] = luid.str();
        output["hip_luid_node_mask"] = properties.luidDeviceNodeMask;
        output["pci_domain"] = properties.pciDomainID;
        output["pci_bus"] = properties.pciBusID;
        output["pci_device"] = properties.pciDeviceID;
    }
    std::cout << output.dump(2) << '\n';
    return error == hipSuccess && status == LIGHT_OK ? 0 : 1;
}
