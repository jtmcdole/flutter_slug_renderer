#include <dxgi1_6.h>
#include <flutter/dart_project.h>
#include <flutter/flutter_view_controller.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "flutter_window.h"
#include "utils.h"

namespace {

struct GpuSelection {
  flutter::GpuPreference preference = flutter::GpuPreference::NoPreference;
  const char* mode_label = "auto";
};

std::string ToLowerAscii(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  return value;
}

bool TryParseGpuPreference(const std::string& raw, GpuSelection* out) {
  const std::string token = ToLowerAscii(raw);
  if (token == "high" || token == "high-performance" ||
      token == "high_performance" || token == "dgpu" || token == "discrete" ||
      token == "nvidia") {
    out->preference = flutter::GpuPreference::HighPerformancePreference;
    out->mode_label = "high";
    return true;
  }
  if (token == "low" || token == "low-power" || token == "low_power" ||
      token == "igpu" || token == "integrated" || token == "intel") {
    out->preference = flutter::GpuPreference::LowPowerPreference;
    out->mode_label = "low";
    return true;
  }
  if (token == "auto" || token == "default" || token == "none") {
    out->preference = flutter::GpuPreference::NoPreference;
    out->mode_label = "auto";
    return true;
  }
  return false;
}

std::string ReadEnvAscii(const char* name) {
  const DWORD len = ::GetEnvironmentVariableA(name, nullptr, 0);
  if (len == 0) {
    return {};
  }
  std::string buffer(len, '\0');
  const DWORD written = ::GetEnvironmentVariableA(name, buffer.data(), len);
  if (written == 0 || written >= len) {
    return {};
  }
  buffer.resize(written);
  return buffer;
}

GpuSelection ResolveGpuSelection(const std::vector<std::string>& args) {
  GpuSelection selection;
  const std::string env_value = ReadEnvAscii("GPU_TEXT_GPU_PREFERENCE");
  if (!env_value.empty()) {
    TryParseGpuPreference(env_value, &selection);
  }

  constexpr const char kPrefix[] = "--gpu=";
  constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "--") {
      break;
    }
    if (arg.size() > kPrefixLen && arg.compare(0, kPrefixLen, kPrefix) == 0) {
      TryParseGpuPreference(arg.substr(kPrefixLen), &selection);
    } else if (arg == "--gpu" && i + 1 < args.size()) {
      TryParseGpuPreference(args[++i], &selection);
    }
  }
  return selection;
}

std::wstring QueryPreferredDxgiAdapterName(flutter::GpuPreference preference) {
  using CreateFactory1Fn = HRESULT(WINAPI*)(REFIID, void**);
  HMODULE dxgi_module = ::LoadLibraryW(L"dxgi.dll");
  if (!dxgi_module) {
    return {};
  }
  std::wstring adapter_name;
  auto* create_factory1 = reinterpret_cast<CreateFactory1Fn>(
      ::GetProcAddress(dxgi_module, "CreateDXGIFactory1"));
  if (create_factory1 != nullptr) {
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory1;
    if (SUCCEEDED(create_factory1(IID_PPV_ARGS(&factory1))) && factory1) {
      Microsoft::WRL::ComPtr<IDXGIFactory6> factory6;
      if (SUCCEEDED(factory1.As(&factory6)) && factory6) {
        DXGI_GPU_PREFERENCE dxgi_pref = DXGI_GPU_PREFERENCE_UNSPECIFIED;
        if (preference == flutter::GpuPreference::HighPerformancePreference) {
          dxgi_pref = DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE;
        } else if (preference == flutter::GpuPreference::LowPowerPreference) {
          dxgi_pref = DXGI_GPU_PREFERENCE_MINIMUM_POWER;
        }
        for (UINT index = 0;; ++index) {
          Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
          if (FAILED(factory6->EnumAdapterByGpuPreference(
                  index, dxgi_pref, IID_PPV_ARGS(&adapter)))) {
            break;
          }
          DXGI_ADAPTER_DESC1 desc = {};
          if (SUCCEEDED(adapter->GetDesc1(&desc)) &&
              (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            adapter_name = desc.Description;
            break;
          }
        }
      }
      if (adapter_name.empty()) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (SUCCEEDED(factory1->EnumAdapters1(0, &adapter)) && adapter) {
          DXGI_ADAPTER_DESC1 desc = {};
          if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            adapter_name = desc.Description;
          }
        }
      }
    }
  }
  ::FreeLibrary(dxgi_module);
  return adapter_name;
}

std::wstring Utf16FromAscii(const char* ascii) {
  std::wstring out;
  if (ascii == nullptr) {
    return out;
  }
  for (const char* p = ascii; *p != '\0'; ++p) {
    out.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*p)));
  }
  return out;
}

}  // namespace

int APIENTRY wWinMain(_In_ HINSTANCE instance, _In_opt_ HINSTANCE prev,
                      _In_ wchar_t *command_line, _In_ int show_command) {
  // Attach to console when present (e.g., 'flutter run') or create a
  // new console when running with a debugger.
  if (!::AttachConsole(ATTACH_PARENT_PROCESS) && ::IsDebuggerPresent()) {
    CreateAndAttachConsole();
  }

  // Initialize COM, so that it is available for use in the library and/or
  // plugins.
  ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

  flutter::DartProject project(L"data");
  project.set_impeller_switch(flutter::ImpellerSwitch::Enabled);
  project.set_enable_flutter_gpu(true);

  std::vector<std::string> command_line_arguments =
      GetCommandLineArguments();

  const GpuSelection gpu_selection =
      ResolveGpuSelection(command_line_arguments);
  project.set_gpu_preference(gpu_selection.preference);

  const std::wstring adapter_wide =
      QueryPreferredDxgiAdapterName(gpu_selection.preference);
  const std::string adapter_utf8 =
      adapter_wide.empty() ? "Unknown GPU" : Utf8FromUtf16(adapter_wide.c_str());
  const std::string gpu_label =
      adapter_utf8 + " (" + gpu_selection.mode_label + ")";
  command_line_arguments.push_back("--gpu-adapter=" + gpu_label);

  project.set_dart_entrypoint_arguments(std::move(command_line_arguments));

  const std::wstring window_title =
      adapter_wide.empty()
          ? L"gpu_text"
          : L"gpu_text [" + adapter_wide + L" (" +
                Utf16FromAscii(gpu_selection.mode_label) + L")]";

  FlutterWindow window(project);
  Win32Window::Point origin(10, 10);
  Win32Window::Size size(1280, 720);
  if (!window.Create(window_title, origin, size)) {
    return EXIT_FAILURE;
  }
  window.SetQuitOnClose(true);

  ::MSG msg;
  while (::GetMessage(&msg, nullptr, 0, 0)) {
    ::TranslateMessage(&msg);
    ::DispatchMessage(&msg);
  }

  ::CoUninitialize();
  return EXIT_SUCCESS;
}
