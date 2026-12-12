include(GoogleTest)

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

function(add_dsp_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name}
        PRIVATE
            perc17::dsp
            GTest::gtest_main
    )
    gtest_discover_tests(${target_name})
endfunction()

add_dsp_test(TestAllpass TestAllpass.cpp)
add_dsp_test(TestBiquad TestBiquad.cpp)
add_dsp_test(TestBitcrusher TestBitcrusher.cpp)
add_dsp_test(TestDCBlocker TestDCBlocker.cpp)
add_dsp_test(TestDelayLine TestDelayLine.cpp)
add_dsp_test(TestDryWet TestDryWet.cpp)
add_dsp_test(TestFDNReverb TestFDNReverb.cpp)
add_dsp_test(TestFFT TestFFT.cpp)
add_dsp_test(TestFilterChain TestFilterChain.cpp)
add_dsp_test(TestFilterDesign TestFilterDesign.cpp)
add_dsp_test(TestFrequencyResponse TestFrequencyResponse.cpp)
add_dsp_test(TestLFO TestLFO.cpp)
add_dsp_test(TestMath TestMath.cpp)
add_dsp_test(TestOnePole TestOnePole.cpp)
add_dsp_test(TestParametricEQ TestParametricEQ.cpp)
add_dsp_test(TestSoftClipper TestSoftClipper.cpp)
add_dsp_test(TestSpanDelayLine TestSpanDelayLine.cpp)
add_dsp_test(TestSpectrumAnalyzer TestSpectrumAnalyzer.cpp)
add_dsp_test(TestSteppedClock TestSteppedClock.cpp)
add_dsp_test(TestWindowedReader TestWindowedReader.cpp)
