# native/fuzz -- libFuzzer targets for everything that reads outside input.
# Built only by the fuzz preset; each runs as a CTest test named fuzz.<name>.
exosuit_add_fuzzer(limiter_fuzz limiter_fuzz.cpp exosuit_native)
exosuit_add_fuzzer(envelope_fuzz envelope_fuzz.cpp exosuit_native)
exosuit_add_fuzzer(allocator_fuzz allocator_fuzz.cpp exosuit_native)
exosuit_add_fuzzer(stance_fuzz stance_fuzz.cpp exosuit_native)
