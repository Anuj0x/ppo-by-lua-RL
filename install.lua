#!/usr/bin/env lua
-- Installation script for PPO Lua dependencies

print("Installing PPO Lua dependencies...")

-- Check if luarocks is available
local has_luarocks = os.execute("luarocks --version >nul 2>&1")
if has_luarocks ~= 0 then
    print("Warning: luarocks not found. Please install luarocks first.")
    print("On Ubuntu/Debian: sudo apt-get install luarocks")
    os.exit(1)
end

-- Install required packages
local packages = {
    "torch",
    "nn",
    "optim",
    "paths"
}

for _, package in ipairs(packages) do
    print("Installing " .. package .. "...")
    local result = os.execute("luarocks install " .. package)
    if result ~= 0 then
        print("Failed to install " .. package)
    end
end

print("Installation complete!")
print("You can now run: lua ppo.lua --train 1000 0")
