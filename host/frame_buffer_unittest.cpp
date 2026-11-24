// Copyright (C) 2018 The Android Open Source Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "frame_buffer.h"

#include <memory>
#include <atomic>
#include <cstddef>
#include <future>
#include <thread>

#include "gfxstream/common/testing/graphics_test_environment.h"
#include "gfxstream/files/PathUtils.h"
#include "gfxstream/host/color_buffer_interface.h"
#include "gfxstream/host/display_operations.h"
#include "gfxstream/host/features.h"
#include "gfxstream/host/file_stream.h"
#include "gfxstream/host/gfxstream_format.h"
#include "gfxstream/host/mem_stream.h"
#include "gfxstream/host/testing/GLSnapshotTesting.h"
#include "gfxstream/host/testing/GLTestUtils.h"
#include "gfxstream/host/testing/OSWindow.h"
#include "gfxstream/host/testing/SampleApplication.h"
#include "gfxstream/host/testing/ShaderUtils.h"
#include "gfxstream/host/window_operations.h"
#include "gfxstream/system/System.h"
#include "render_channel_impl.h"
#include "render_thread_info.h"

#ifdef _MSC_VER
#include "gfxstream/msvc.h"
#else
#include <sys/time.h>
#endif

namespace gfxstream {
namespace host {
namespace {

using gfxstream::host::FeatureSet;
using gfxstream::host::StdioStream;
using gl::EGLDispatch;
using gl::GLESApi_3_0;
using gl::LazyLoadedEGLDispatch;
using gl::LazyLoadedGLESv2Dispatch;

class FrameBufferTest : public ::testing::Test {
  public:
    FrameBufferTest() = default;

  protected:
    static void SetUpTestSuite() {
        ASSERT_THAT(gfxstream::testing::SetupGraphicsTestEnvironment(), ::testing::IsTrue())
            << "Failed to configured graphics test environment!";
    }

    void SetUp() override {
        const EGLDispatch* egl = LazyLoadedEGLDispatch::get();
        ASSERT_NE(nullptr, egl);
        ASSERT_NE(nullptr, LazyLoadedGLESv2Dispatch::get());

        bool useHostGpu = shouldUseHostGpu();
        mWindow = createOrGetTestWindow(mXOffset, mYOffset, mWidth, mHeight);
        mUseSubWindow = mWindow != nullptr;

        FeatureSet features = {};
        features.EglOnEgl.setEnabled(!useHostGpu);

        if (mUseSubWindow) {
            ASSERT_NE(nullptr, mWindow->getFramebufferNativeWindow());

            EXPECT_TRUE(
                FrameBuffer::initialize(mWidth, mHeight, features, mUseSubWindow));
            mFb = FrameBuffer::getFB();
            EXPECT_NE(nullptr, mFb);

            mFb->setupSubWindow(
                (FBNativeWindowType)(uintptr_t)
                mWindow->getFramebufferNativeWindow(),
                0, 0,
                mWidth, mHeight, mWidth, mHeight,
                mWindow->getDevicePixelRatio(), 0, false, false);
            mWindow->messageLoop();
        } else {
            gfxstream::base::setEnvironmentVariable("ANDROID_EMU_HEADLESS", "1");
            EXPECT_TRUE(
                FrameBuffer::initialize(mWidth, mHeight, features, mUseSubWindow));
            mFb = FrameBuffer::getFB();
            ASSERT_NE(nullptr, mFb);
        }
        EXPECT_EQ(EGL_SUCCESS, egl->eglGetError());

        mRenderThreadInfo = new RenderThreadInfo();
        mRenderThreadInfo->initGl(mFb->getEmulationGl());
    }

    virtual void TearDown() override {
        FrameBuffer::finalize();
        mFb = nullptr;

        delete mRenderThreadInfo;
        EXPECT_EQ(EGL_SUCCESS, LazyLoadedEGLDispatch::get()->eglGetError())
                << "FrameBufferTest TearDown found EGL error";
    }

    void saveSnapshot() {
        mSnapshotStream = std::make_unique<MemStream>();
        mSnapshotTextureSaverLoader = std::make_shared<InMemoryTextureSaverLoader>();
        mFb->onSave(mSnapshotStream.get(), mSnapshotTextureSaverLoader);

    }

    void loadSnapshot() {
        // unbind so load will destroy previous objects
        mFb->bindContext(0, 0, 0);

        mSnapshotStream->rewind();
        mFb->onLoad(mSnapshotStream.get(), mSnapshotTextureSaverLoader);

    }

    bool mUseSubWindow = false;
    OSWindow* mWindow = nullptr;
    FrameBuffer* mFb = nullptr;
    RenderThreadInfo* mRenderThreadInfo = nullptr;

    std::unique_ptr<MemStream> mSnapshotStream;
    std::shared_ptr<InMemoryTextureSaverLoader> mSnapshotTextureSaverLoader;

    int mWidth = 256;
    int mHeight = 256;
    int mXOffset= 400;
    int mYOffset= 400;
};

// Tests that framebuffer initialization and finalization works.
TEST_F(FrameBufferTest, FrameBufferBasic) {
}

class VulkanFrameRecordingTest : public ::testing::TestWithParam<GfxstreamFormat> {
  protected:
    void SetUp() override {
        ASSERT_TRUE(gfxstream::testing::SetupGraphicsTestEnvironment());
        FeatureSet features;
        features.Vulkan.setEnabled(true);
        features.GuestVulkanOnly.setEnabled(true);
        features.VulkanNativeSwapchain.setEnabled(true);
        features.GlDirectMem.setEnabled(true);
        ASSERT_TRUE(FrameBuffer::initialize(kWidth, kHeight, features, false));
        mFb = FrameBuffer::getFB();
        ASSERT_NE(mFb, nullptr);
        ASSERT_EQ(mFb->getEmulationGl(), nullptr);
        ASSERT_FALSE(mFb->asyncReadbackSupported());
    }

    void TearDown() override {
        FrameBuffer::finalize();
    }

    static void onPost(void* context, uint32_t displayId, int width, int height,
                       int ydir, int format, int type, unsigned char* pixels) {
        auto* test = static_cast<VulkanFrameRecordingTest*>(context);
        EXPECT_EQ(displayId, 0u);
        EXPECT_EQ(width, kWidth);
        EXPECT_EQ(height, kHeight);
        test->mPixels.assign(pixels, pixels + kWidth * kHeight * 4);
        std::vector<uint8_t> copied(test->mPixels.size(), 0);
        test->mFb->getPixels(copied.data(), copied.size(), displayId);
        EXPECT_EQ(copied, test->mPixels);
        ++test->mCallbacks;
    }

    static constexpr int kWidth = 8;
    static constexpr int kHeight = 4;
    FrameBuffer* mFb = nullptr;
    std::vector<uint8_t> mPixels;
    int mCallbacks = 0;
};

TEST_P(VulkanFrameRecordingTest, CapturesRepostsAndRestartsWithoutGl) {
    const auto handle = mFb->createColorBuffer(kWidth, kHeight, GetParam());
    ASSERT_NE(handle, 0u);
    ASSERT_EQ(mFb->openColorBuffer(handle), 0);

    std::vector<uint8_t> rgba(kWidth * kHeight * 4);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        rgba[i] = static_cast<uint8_t>(i);
        rgba[i + 1] = 31;
        rgba[i + 2] = 199;
        rgba[i + 3] = 255;
    }
    auto bgra = rgba;
    for (size_t i = 0; i < bgra.size(); i += 4) {
        std::swap(bgra[i], bgra[i + 2]);
    }
    auto& input = GetParam() == GfxstreamFormat::B8G8R8A8_UNORM ? bgra : rgba;
    ASSERT_TRUE(mFb->updateColorBuffer(handle, 0, 0, kWidth, kHeight, GetParam(), input.data()));

    // Removing a callback before any recording must not wait on an unstarted worker.
    mFb->setPostCallback(nullptr, nullptr, 0, true);
    mFb->setPostCallback(onPost, this, 0, true);
    ASSERT_TRUE(mFb->post(handle));
    ASSERT_EQ(mCallbacks, 1);
    EXPECT_EQ(mPixels, bgra);

    ASSERT_TRUE(mFb->repost());
    EXPECT_EQ(mCallbacks, 2);
    EXPECT_EQ(mPixels, bgra);
    mFb->flushReadPipeline(0);
    EXPECT_EQ(mCallbacks, 2);

    mFb->setPostCallback(nullptr, nullptr, 0, true);
    ASSERT_TRUE(mFb->post(handle));
    EXPECT_EQ(mCallbacks, 2);

    mFb->setPostCallback(onPost, this, 0, false);
    ASSERT_TRUE(mFb->repost());
    EXPECT_EQ(mCallbacks, 3);
    EXPECT_EQ(mPixels, rgba);
    mFb->setPostCallback(nullptr, nullptr, 0, false);
    mFb->closeColorBuffer(handle);
}

INSTANTIATE_TEST_SUITE_P(
    NativeFormats, VulkanFrameRecordingTest,
    ::testing::Values(GfxstreamFormat::R8G8B8A8_UNORM, GfxstreamFormat::B8G8R8A8_UNORM));

static void checkGuestFrameNotifications(FrameBuffer* fb, int width, int height,
                                        GfxstreamFormat format) {
    struct OriginalEventLayout {
        FrameBufferChange change;
        uint64_t frameNumber;
    };
    static_assert(sizeof(FrameBufferChangeEvent) == sizeof(OriginalEventLayout));
    static_assert(offsetof(FrameBufferChangeEvent, frameNumber) ==
                  offsetof(OriginalEventLayout, frameNumber));
    const auto handle = fb->createColorBuffer(width, height, format);
    ASSERT_NE(handle, 0u);
    ASSERT_EQ(fb->openColorBuffer(handle), 0);
    std::vector<FrameBufferChangeEvent> events;
    base::RaiiEventListener<FrameBuffer, FrameBufferChangeEvent> listener(
        fb, [&](FrameBufferChangeEvent event) { events.push_back(event); });

    ASSERT_TRUE(fb->post(handle));
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.back().change, FrameBufferChange::FrameReady);
    const auto firstFrameNumber = events.back().frameNumber;

    for (int repaint = 0; repaint < 120; ++repaint) {
        ASSERT_TRUE(fb->repost());
        ASSERT_EQ(events.size(), size_t(repaint + 2));
        EXPECT_EQ(events.back().change, FrameBufferChange::FrameRepaint);
        EXPECT_EQ(events.back().frameNumber, firstFrameNumber + repaint + 1);
    }

    const auto completed = std::make_shared<std::promise<void>>();
    auto completion = completed->get_future();
    fb->postWithCallback(handle, [completed](std::shared_future<void> ready) {
        ready.wait();
        completed->set_value();
    });
    ASSERT_EQ(completion.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ASSERT_EQ(events.size(), 122u);
    EXPECT_EQ(events.back().change, FrameBufferChange::FrameReady);

#if GFXSTREAM_ENABLE_HOST_GLES
    // Changing the background size forces a repaint without a timing dependency.
    const uint8_t background[] = {0, 0, 0, 255};
    fb->setScreenBackground(1, 1, background);
    ASSERT_EQ(events.size(), 123u);
    EXPECT_EQ(events.back().change, FrameBufferChange::FrameRepaint);
    EXPECT_EQ(events.back().frameNumber, firstFrameNumber + 122);
    fb->setScreenBackground(0, 0, nullptr);
    ASSERT_EQ(events.size(), 124u);
    EXPECT_EQ(events.back().change, FrameBufferChange::FrameRepaint);
    EXPECT_EQ(events.back().frameNumber, firstFrameNumber + 123);
#endif

    const auto validEvents = events.size();
    EXPECT_FALSE(fb->post(0));
    EXPECT_EQ(events.size(), validEvents);
    fb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, DistinguishesGuestFramesFromRepaints) {
    checkGuestFrameNotifications(mFb, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
}

TEST_P(VulkanFrameRecordingTest, DistinguishesGuestFramesFromRepaints) {
    checkGuestFrameNotifications(mFb, kWidth, kHeight, GetParam());
}

TEST_P(VulkanFrameRecordingTest, NotifiesRepaintsWithTabPresentation) {
    const auto previous = get_gfxstream_multi_display_operations();
    auto ops = previous;
    ops.get_presentation_view = [](gfxstream_display_view* view) {
        *view = {};
        return true;
    };
    set_gfxstream_multi_display_operations(ops);
    checkGuestFrameNotifications(mFb, kWidth, kHeight, GetParam());
    set_gfxstream_multi_display_operations(previous);
}

static void checkGuestActivity(FrameBuffer* fb, int width, int height, GfxstreamFormat format) {
    const auto handle = fb->createColorBuffer(width, height, format);
    ASSERT_NE(handle, 0u);
    ASSERT_EQ(fb->openColorBuffer(handle), 0);
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
    ASSERT_TRUE(fb->post(handle));
    EXPECT_TRUE(fb->hasGuestPostedAFrame());
    fb->resetGuestPostedAFrame();
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
    ASSERT_TRUE(fb->repost());
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
#if GFXSTREAM_ENABLE_HOST_GLES
    const uint8_t background[] = {0, 0, 0, 255};
    fb->setScreenBackground(1, 1, background);
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
    fb->setScreenBackground(0, 0, nullptr);
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
#endif
    ASSERT_TRUE(fb->post(handle));
    EXPECT_TRUE(fb->hasGuestPostedAFrame());
    fb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, RepaintsDoNotMarkGuestActivity) {
    checkGuestActivity(mFb, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
}

TEST_P(VulkanFrameRecordingTest, RepaintsDoNotMarkGuestActivity) {
    checkGuestActivity(mFb, kWidth, kHeight, GetParam());
}

static void checkRepostWithoutGuestFrame(FrameBuffer* fb) {
    size_t notifications = 0;
    base::RaiiEventListener<FrameBuffer, FrameBufferChangeEvent> listener(
        fb, [&](FrameBufferChangeEvent) { ++notifications; });
    EXPECT_FALSE(fb->repost());
    EXPECT_FALSE(fb->post(0));
    EXPECT_FALSE(fb->repost());
    EXPECT_EQ(notifications, 0u);
    EXPECT_FALSE(fb->hasGuestPostedAFrame());
}

TEST_F(FrameBufferTest, RepostRequiresGuestFrame) {
    checkRepostWithoutGuestFrame(mFb);
}

TEST_P(VulkanFrameRecordingTest, RepostRequiresGuestFrame) {
    checkRepostWithoutGuestFrame(mFb);
}

TEST_P(VulkanFrameRecordingTest, ConcurrentFrameNotificationsRemainOrdered) {
    const auto handle = mFb->createColorBuffer(kWidth, kHeight, GetParam());
    ASSERT_NE(handle, 0u);
    ASSERT_EQ(mFb->openColorBuffer(handle), 0);
    ASSERT_TRUE(mFb->post(handle));
    std::vector<FrameBufferChangeEvent> events;
    base::RaiiEventListener<FrameBuffer, FrameBufferChangeEvent> listener(
        mFb, [&](FrameBufferChangeEvent event) {
            events.push_back(event);
            // Activity queries are allowed from a listener while events are dispatched.
            mFb->hasGuestPostedAFrame();
            std::this_thread::yield();
        });
    std::promise<void> start;
    const auto ready = start.get_future().share();
    std::atomic_bool succeeded{true};
    constexpr int kFrames = 1000;
    std::vector<std::thread> workers;
    for (int producer = 0; producer < 3; ++producer) {
        workers.emplace_back([&, producer] {
            ready.wait();
            for (int i = 0; i < kFrames; ++i) {
                if (!(producer == 0 ? mFb->repost() : mFb->post(handle))) succeeded = false;
            }
        });
    }
    workers.emplace_back([&] {
        ready.wait();
        for (int i = 0; i < kFrames; ++i) {
            mFb->resetGuestPostedAFrame();
            mFb->hasGuestPostedAFrame();
        }
    });
    start.set_value();
    for (auto& worker : workers) worker.join();
    ASSERT_TRUE(succeeded);
    ASSERT_EQ(events.size(), size_t(3 * kFrames));
    int guestFrames = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        EXPECT_EQ(events[i].frameNumber, events.front().frameNumber + i);
        if (events[i].change == FrameBufferChange::FrameReady) ++guestFrames;
    }
    EXPECT_EQ(guestFrames, 2 * kFrames);
    mFb->closeColorBuffer(handle);
}

// Tests the creation of a single color buffer for the framebuffer.
TEST_F(FrameBufferTest, CreateColorBuffer) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    // FramBuffer::finalize handles color buffer destruction here
}

// Tests both creation and closing a color buffer.
TEST_F(FrameBufferTest, CreateCloseColorBuffer) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    mFb->closeColorBuffer(handle);
}

// Tests create, open, and close color buffer.
TEST_F(FrameBufferTest, CreateOpenCloseColorBuffer) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));
    mFb->closeColorBuffer(handle);
}

// Tests that the color buffer can be update with a test pattern and that
// the test pattern can be read back from the color buffer.
TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead =
        createTestTextureRGBA8888SingleColor(mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);
    mFb->readColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forRead.data(),
                         forRead.size());

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(), forRead.data()));

    mFb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_ReadYUV420) {
    HandleType handle = mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::YV21);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead = createTestPatternRGBA8888(mWidth, mHeight);
    memset(forRead.data(), 0x0, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));
    memset(forRead.data(), 0xff, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));

    mFb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_ReadNV12) {
    HandleType handle = mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::NV12);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead = createTestPatternRGBA8888(mWidth, mHeight);
    memset(forRead.data(), 0x0, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));
    memset(forRead.data(), 0xff, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));

    mFb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_ReadNV12TOYUV420) {
    // nv12
    mWidth = 8;
    mHeight = 8;
    HandleType handle_nv12 = mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::NV12);
    EXPECT_NE((HandleType)0, handle_nv12);
    EXPECT_EQ(0, mFb->openColorBuffer(handle_nv12));

    uint8_t forUpdate[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                           2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
                           2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3};

    uint8_t golden[] = {
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    };

    mFb->updateColorBuffer(handle_nv12, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate);

    // yuv420
    HandleType handle_yuv420 = mFb->createColorBuffer(
            mWidth, mHeight, GfxstreamFormat::YV21);
    EXPECT_NE((HandleType)0, handle_yuv420);
    EXPECT_EQ(0, mFb->openColorBuffer(handle_yuv420));

    uint32_t textures[2] = {1, 2};

    mFb->swapTexturesAndUpdateColorBuffer(handle_nv12, 0, 0, mWidth, mHeight,
                                          GL_RGBA, GL_UNSIGNED_BYTE,
                                          FRAMEWORK_FORMAT_NV12, textures);
    mFb->swapTexturesAndUpdateColorBuffer(handle_yuv420, 0, 0, mWidth, mHeight,
                                          GL_RGBA, GL_UNSIGNED_BYTE,
                                          FRAMEWORK_FORMAT_NV12, textures);

    uint8_t forRead[sizeof(golden)];
    memset(forRead, 0x0, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle_yuv420, 0, 0, mWidth, mHeight, forRead,
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(
            ImageMatches(mWidth, mHeight * 3 / 2, 1, mWidth, golden, forRead));

    mFb->closeColorBuffer(handle_nv12);
    mFb->closeColorBuffer(handle_yuv420);
}

TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_ReadYV12) {
    mWidth = 20 * 16;
    HandleType handle = mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::YV12);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead = createTestPatternRGBA8888(mWidth, mHeight);
    memset(forRead.data(), 0x0, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));
    memset(forRead.data(), 0xff, mWidth * mHeight * 3 / 2);
    mFb->readColorBufferYUV(handle, 0, 0, mWidth, mHeight, forRead.data(),
                            mWidth * mHeight * 3 / 2);

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));

    mFb->closeColorBuffer(handle);
}

// bug: 110105029
// Tests that color buffer updates should not fail if there is a format change.
// Needed to accomodate format-changing behavior from the guest gralloc.
TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_FormatChange) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead =
        createTestTextureRGBA8888SingleColor(mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);
    mFb->readColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forRead.data(),
                         forRead.size());

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(),
                             forRead.data()));

    mFb->closeColorBuffer(handle);
}

// Regression test for b/462496183: ensure compatibility with older guests that
// are not using virtio gpu and are instead still using GLenums for format params.
TEST_F(FrameBufferTest, CreateOpenUpdateCloseColorBuffer_RGB565) {
    constexpr const uint32_t kWidth = 1024;
    constexpr const uint32_t kHeight = 1024;

    HandleType colorBufferHandle =
        mFb->createColorBuffer(kWidth, kHeight, GfxstreamFormat::R5G6B5_UNORM);
    ASSERT_THAT(colorBufferHandle, ::testing::Ne(0));

    for (int i = 0; i < 10; i++) {
        constexpr const uint32_t kBpp = 2;
        std::vector<uint8_t> buffer(kWidth * kHeight * kBpp);

        mFb->readColorBufferDeprecated(colorBufferHandle, 0, 0, kWidth, kHeight,
                                       GL_RGB, GL_UNSIGNED_SHORT_5_6_5, buffer.data(),
                                       buffer.size());
        mFb->updateColorBufferDeprecated(colorBufferHandle, 0, 0, kWidth, kHeight,
                                         GL_RGB, GL_UNSIGNED_SHORT_5_6_5, buffer.data());
    }

    mFb->closeColorBuffer(colorBufferHandle);
}

// Tests obtaining EGL configs from FrameBuffer.
TEST_F(FrameBufferTest, Configs) {
    EGLint numConfigs = 0;
    EGLint numAttribs = 0;
    mFb->getNumConfigs(&numConfigs, &numAttribs);
    EXPECT_GE(numConfigs, 0);

    std::vector<GLuint> buffer((numConfigs + 1) * numAttribs, 0);
    mFb->getConfigs(buffer.size(), buffer.data());
}

// Tests creating GL context from FrameBuffer.
TEST_F(FrameBufferTest, CreateEmulatedEglContext) {
    HandleType handle = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    EXPECT_NE((HandleType)0, handle);
}

// Tests creating window surface from FrameBuffer.
TEST_F(FrameBufferTest, CreateEmulatedEglWindowSurface) {
    HandleType handle = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);
    EXPECT_NE((HandleType)0, handle);
}

// Tests eglMakeCurrent from FrameBuffer.
TEST_F(FrameBufferTest, CreateBindEmulatedEglContext) {
    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);
    EXPECT_TRUE(mFb->bindContext(context, surface, surface));
}

// A basic blit test that simulates what the guest system does in one pass
// of draw + eglSwapBuffers:
// 1. Draws in OpenGL with glClear.
// 2. Calls flushEmulatedEglWindowSurfaceColorBuffer(), which is the "backing operation" of
// ANativeWindow::queueBuffer in the guest.
// 3. Calls post() with the resulting color buffer, the backing operation of fb device "post"
// in the guest.
TEST_F(FrameBufferTest, BasicBlit) {
    auto gl = LazyLoadedGLESv2Dispatch::get();

    HandleType colorBuffer =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);

    EXPECT_TRUE(mFb->bindContext(context, surface, surface));
    EXPECT_TRUE(mFb->setEmulatedEglWindowSurfaceColorBuffer(surface, colorBuffer));

    float colors[3][4] = {
        { 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f, 1.0f, 0.0f, 1.0f},
        { 0.0f, 0.0f, 1.0f, 1.0f},
    };

    for (int i = 0; i < 3; i++) {
        float* color = colors[i];

        gl->glClearColor(color[0], color[1], color[2], color[3]);
        gl->glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        mFb->flushEmulatedEglWindowSurfaceColorBuffer(surface);

        TestTexture targetBuffer =
            createTestTextureRGBA8888SingleColor(
                mWidth, mHeight, color[0], color[1], color[2], color[3]);

        TestTexture forRead =
            createTestTextureRGBA8888SingleColor(
                mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);

        mFb->readColorBuffer(colorBuffer, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM,
                             forRead.data(), forRead.size());

        EXPECT_TRUE(
            ImageMatches(
                mWidth, mHeight, 4, mWidth,
                targetBuffer.data(), forRead.data()));

        if (mUseSubWindow) {
            mFb->post(colorBuffer);
            mWindow->messageLoop();
        }
    }

    EXPECT_TRUE(mFb->bindContext(0, 0, 0));
    mFb->closeColorBuffer(colorBuffer);
    mFb->closeColorBuffer(colorBuffer);
    mFb->destroyEmulatedEglWindowSurface(surface);
}

// Tests that snapshot works with an empty FrameBuffer.
TEST_F(FrameBufferTest, SnapshotSmokeTest) {
    saveSnapshot();
    loadSnapshot();
}

// Tests that the snapshot restores the clear color state, by changing the clear
// color in between save and load. If this fails, it means failure to restore a
// number of different states from GL contexts.
TEST_F(FrameBufferTest, SnapshotPreserveColorClear) {
    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);
    EXPECT_TRUE(mFb->bindContext(context, surface, surface));

    auto gl = LazyLoadedGLESv2Dispatch::get();
    gl->glClearColor(1, 1, 1, 1);
    gl->glClear(GL_COLOR_BUFFER_BIT);
    EXPECT_TRUE(compareGlobalGlFloatv(gl, GL_COLOR_CLEAR_VALUE, {1, 1, 1, 1}));

    saveSnapshot();

    gl->glClearColor(0.5, 0.5, 0.5, 0.5);
    EXPECT_TRUE(compareGlobalGlFloatv(gl, GL_COLOR_CLEAR_VALUE,
                                      {0.5, 0.5, 0.5, 0.5}));

    loadSnapshot();
    EXPECT_TRUE(mFb->bindContext(context, surface, surface));

    EXPECT_TRUE(compareGlobalGlFloatv(gl, GL_COLOR_CLEAR_VALUE, {1, 1, 1, 1}));
}

// Tests that snapshot works to save the state of a single ColorBuffer; we
// upload a test pattern to the ColorBuffer, take a snapshot, load it, and
// verify that the contents are the same.
TEST_F(FrameBufferTest, SnapshotSingleColorBuffer) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    saveSnapshot();
    loadSnapshot();

    TestTexture forRead =
        createTestTextureRGBA8888SingleColor(mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);
    mFb->readColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forRead.data(),
                         forRead.size());

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(), forRead.data()));

    mFb->closeColorBuffer(handle);
}

// bug: 111360779
// Tests that the ColorBuffer is successfully updated even if a reformat happens
// on restore; the reformat may mess up the texture restore logic.
// In ColorBuffer::subUpdate, this test is known to fail if touch() is moved after the
// reformat.
TEST_F(FrameBufferTest, SnapshotColorBufferSubUpdateRestore) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);

    saveSnapshot();
    loadSnapshot();

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead =
        createTestTextureRGBA8888SingleColor(mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);
    mFb->readColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forRead.data(),
                         forRead.size());

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(), forRead.data()));

    mFb->closeColorBuffer(handle);
}

// Tests rate of draw calls with no guest/host communication, but with translator.
static constexpr uint32_t kDrawCallLimit = 50000;

TEST_F(FrameBufferTest, DrawCallRate) {
    HandleType colorBuffer =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);

    EXPECT_TRUE(mFb->bindContext(context, surface, surface));
    EXPECT_TRUE(mFb->setEmulatedEglWindowSurfaceColorBuffer(surface, colorBuffer));

    auto gl = LazyLoadedGLESv2Dispatch::get();

    constexpr char vshaderSrc[] = R"(#version 300 es
    precision highp float;

    layout (location = 0) in vec2 pos;
    layout (location = 1) in vec3 color;

    uniform mat4 transform;

    out vec3 color_varying;

    void main() {
        gl_Position = transform * vec4(pos, 0.0, 1.0);
        color_varying = (transform * vec4(color, 1.0)).xyz;
    }
    )";
    constexpr char fshaderSrc[] = R"(#version 300 es
    precision highp float;

    in vec3 color_varying;

    out vec4 fragColor;

    void main() {
        fragColor = vec4(color_varying, 1.0);
    }
    )";

    GLuint program = compileAndLinkShaderProgram(vshaderSrc, fshaderSrc);

    GLint transformLoc = gl->glGetUniformLocation(program, "transform");

    struct VertexAttributes {
        float position[2];
        float color[3];
    };

    const VertexAttributes vertexAttrs[] = {
        { { -0.5f, -0.5f,}, { 0.2, 0.1, 0.9, }, },
        { { 0.5f, -0.5f,}, { 0.8, 0.3, 0.1,}, },
        { { 0.0f, 0.5f,}, { 0.1, 0.9, 0.6,}, },
    };

    GLuint buffer;
    gl->glGenBuffers(1, &buffer);
    gl->glBindBuffer(GL_ARRAY_BUFFER, buffer);
    gl->glBufferData(GL_ARRAY_BUFFER, sizeof(vertexAttrs), vertexAttrs,
                     GL_STATIC_DRAW);

    gl->glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE,
                          sizeof(VertexAttributes), 0);
    gl->glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE,
                              sizeof(VertexAttributes),
                              (GLvoid*)offsetof(VertexAttributes, color));
    gl->glEnableVertexAttribArray(0);
    gl->glEnableVertexAttribArray(1);

    gl->glUseProgram(program);

    gl->glClearColor(0.2f, 0.2f, 0.3f, 0.0f);
    gl->glViewport(0, 0, 1, 1);

    float matrix[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };

    gl->glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    uint32_t drawCount = 0;

    auto cpuTimeStart = gfxstream::base::cpuTime();

    while (drawCount < kDrawCallLimit) {
        gl->glUniformMatrix4fv(transformLoc, 1, GL_FALSE, matrix);
        gl->glBindBuffer(GL_ARRAY_BUFFER, buffer);
        gl->glDrawArrays(GL_TRIANGLES, 0, 3);
        ++drawCount;
    }

    gl->glFinish();

    auto cpuTime = gfxstream::base::cpuTime() - cpuTimeStart;

    uint64_t duration_us = cpuTime.wall_time_us;
    // uint64_t duration_cpu_us = cpuTime.usageUs();

    float ms = duration_us / 1000.0f;
    float sec = duration_us / 1000000.0f;
    float drawCallHz = (float)kDrawCallLimit / sec;

    printf("Drew %u times in %f ms. Rate: %f Hz\n", kDrawCallLimit, ms, drawCallHz);

    // android::perflogger::logDrawCallOverheadTest(
    //     (const char*)gl->glGetString(GL_VENDOR),
    //     (const char*)gl->glGetString(GL_RENDERER),
    //     (const char*)gl->glGetString(GL_VERSION),
    //     "drawArrays", "decoder",
    //     kDrawCallLimit,
    //     (long)drawCallHz,
    //     duration_us,
    //     duration_cpu_us);

    EXPECT_TRUE(mFb->bindContext(0, 0, 0));
    mFb->closeColorBuffer(colorBuffer);
    mFb->closeColorBuffer(colorBuffer);
    mFb->destroyEmulatedEglWindowSurface(surface);
}

// Tests rate of draw calls with only the host driver and no translator.
TEST_F(FrameBufferTest, HostDrawCallRate) {
    HandleType colorBuffer =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);

    EXPECT_TRUE(mFb->bindContext(context, surface, surface));
    EXPECT_TRUE(mFb->setEmulatedEglWindowSurfaceColorBuffer(surface, colorBuffer));

    auto gl = LazyLoadedGLESv2Dispatch::get();

    uint64_t duration_us, duration_cpu_us;
    gl->glTestHostDriverPerformance(kDrawCallLimit, &duration_us, &duration_cpu_us);

    float ms = duration_us / 1000.0f;
    float sec = duration_us / 1000000.0f;
    float drawCallHz = kDrawCallLimit / sec;

    printf("Drew %u times in %f ms. Rate: %f Hz\n", kDrawCallLimit, ms, drawCallHz);

    // android::perflogger::logDrawCallOverheadTest(
    //     (const char*)gl->glGetString(GL_VENDOR),
    //     (const char*)gl->glGetString(GL_RENDERER),
    //     (const char*)gl->glGetString(GL_VERSION),
    //     "drawArrays", "host",
    //     kDrawCallLimit,
    //     (long)drawCallHz,
    //     duration_us,
    //     duration_cpu_us);

    EXPECT_TRUE(mFb->bindContext(0, 0, 0));
    mFb->closeColorBuffer(colorBuffer);
    mFb->closeColorBuffer(colorBuffer);
    mFb->destroyEmulatedEglWindowSurface(surface);
}

// Tests Vulkan interop query.
TEST_F(FrameBufferTest, VulkanInteropQuery) {
    auto egl = LazyLoadedEGLDispatch::get();

    EXPECT_NE(nullptr, egl->eglQueryVulkanInteropSupportANDROID);

    EGLBoolean supported =
        egl->eglQueryVulkanInteropSupportANDROID();

    // Disregard the result for now
    (void)supported;
}

// Tests ColorBuffer with GL_BGRA input.
TEST_F(FrameBufferTest, CreateColorBufferBGRA) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::B8G8R8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    // FramBuffer::finalize handles color buffer destruction here
}

// Test ColorBuffer with GL_RGBA, but read back as GL_BGRA, so that R/B are switched.
// TODO: This doesn't work on NVIDIA EGL, it issues GL_INVALID_OPERATION if the format doesn't
// match.
TEST_F(FrameBufferTest, DISABLED_ReadColorBufferSwitchRedBlue) {
    HandleType handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->openColorBuffer(handle));

    TestTexture forUpdate = createTestPatternRGBA8888(mWidth, mHeight);
    mFb->updateColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate.data());

    TestTexture forRead =
        createTestTextureRGBA8888SingleColor(mWidth, mHeight, 0.0f, 0.0f, 0.0f, 0.0f);
    // Switch red and blue
    mFb->readColorBuffer(handle, 0, 0, mWidth, mHeight, GfxstreamFormat::B8G8R8A8_UNORM,
                         forRead.data(), forRead.size());

    // Switch them back, so we get the original image
    uint8_t* forReadBytes = forRead.data();

    for (int row = 0; row < mHeight; ++row) {
        for (int col = 0; col < mWidth; ++col) {
            uint8_t* pixel = forReadBytes + mWidth * 4 * row + col * 4;
            // In RGBA8:
            //    3 2 1 0
            // 0xAABBGGRR on little endian systems
            // R component: pixel[0]
            // B component: pixel[2]
            uint8_t r = pixel[0];
            uint8_t b = pixel[2];
            pixel[0] = b;
            pixel[2] = r;
        }
    }

    EXPECT_TRUE(ImageMatches(mWidth, mHeight, 4, mWidth, forUpdate.data(), forRead.data()));

    mFb->closeColorBuffer(handle);
}

TEST_F(FrameBufferTest, CreateMultiDisplay) {
    uint32_t id = 1;
    mFb->createDisplay(&id);
    EXPECT_EQ(0, mFb->createDisplay(&id));
    EXPECT_EQ(0, mFb->destroyDisplay(id));
}

TEST_F(FrameBufferTest, BindMultiDisplayColorBuffer) {
    uint32_t id = 2;
    EXPECT_EQ(0, mFb->createDisplay(&id));
    uint32_t handle =
        mFb->createColorBuffer(mWidth, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_NE((HandleType)0, handle);
    EXPECT_EQ(0, mFb->setDisplayColorBuffer(2, handle));
    uint32_t getHandle = 0;
    mFb->getDisplayColorBuffer(id, &getHandle);
    EXPECT_EQ(handle, getHandle);
    uint32_t getId = 0;
    mFb->getColorBufferDisplay(handle, &getId);
    EXPECT_EQ(id, getId);
    mFb->closeColorBuffer(handle);
    EXPECT_EQ(0, mFb->destroyDisplay(id));
}

TEST_F(FrameBufferTest, SetMultiDisplayPosition) {
    uint32_t id = FrameBuffer::s_invalidIdMultiDisplay;
    mFb->createDisplay(&id);
    EXPECT_NE((uint32_t)0, id);
    uint32_t w = mWidth / 2, h = mHeight / 2;
    EXPECT_EQ(0, mFb->setDisplayPose(id, -1, -1, w, h));
    int32_t x, y;
    uint32_t width, height;
    EXPECT_EQ(0, mFb->getDisplayPose(id, &x, &y, &width, &height));
    EXPECT_EQ(w, width);
    EXPECT_EQ(h, height);
    EXPECT_EQ(0, mFb->destroyDisplay(id));
}

TEST_F(FrameBufferTest, SetMultiDisplayColorTransform) {
    uint32_t id = FrameBuffer::s_invalidIdMultiDisplay;
    mFb->createDisplay(&id);
    EXPECT_NE((uint32_t)0, id);
    const float colorTransform[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    EXPECT_EQ(0, mFb->setDisplayColorTransform(id, colorTransform));
    float colorTransformReadback[16] = {};
    EXPECT_EQ(0, mFb->getDisplayColorTransform(id, colorTransformReadback));
    for (int i = 0; i < 16; i++) {
        EXPECT_EQ(colorTransform[i], colorTransformReadback[i]);
    }
    EXPECT_EQ(0, mFb->destroyDisplay(id));
}

TEST_F(FrameBufferTest, ComposeMultiDisplay) {
    LazyLoadedGLESv2Dispatch::get();

    HandleType context = mFb->createEmulatedEglContext(0, 0, GLESApi_3_0);
    HandleType surface = mFb->createEmulatedEglWindowSurface(0, mWidth, mHeight);
    EXPECT_TRUE(mFb->bindContext(context, surface, surface));

    HandleType cb0 =
        mFb->createColorBuffer(mWidth/2, mHeight, GfxstreamFormat::R8G8B8A8_UNORM);
    TestTexture forUpdate0 = createTestTextureRGBA8888SingleColor(mWidth/2, mHeight, 1.0f, 1.0f, 1.0f, 1.0f);
    EXPECT_EQ(0, mFb->openColorBuffer(cb0));
    mFb->updateColorBuffer(cb0, 0, 0, mWidth/2, mHeight, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate0.data());

    uint32_t cb1 =
        mFb->createColorBuffer(mWidth/2, mHeight/2, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_EQ(0, mFb->openColorBuffer(cb1));
    TestTexture forUpdate1 = createTestTextureRGBA8888SingleColor(mWidth/2, mHeight/2, 1.0f, 0.0f, 0.0f, 1.0f);
    mFb->updateColorBuffer(cb1, 0, 0, mWidth/2, mHeight/2, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate1.data());

    uint32_t cb2 =
        mFb->createColorBuffer(mWidth/4, mHeight/2, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_EQ(0, mFb->openColorBuffer(cb2));
    TestTexture forUpdate2 = createTestTextureRGBA8888SingleColor(mWidth/4, mHeight/2, 0.0f, 1.0f, 0.0f, 1.0f);
    mFb->updateColorBuffer(cb2, 0, 0, mWidth/4, mHeight/2, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate2.data());

    uint32_t cb3 =
        mFb->createColorBuffer(mWidth/4, mHeight/4, GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_EQ(0, mFb->openColorBuffer(cb3));
    TestTexture forUpdate3 = createTestTextureRGBA8888SingleColor(mWidth/4, mHeight/4, 0.0f, 0.0f, 1.0f, 1.0f);
    mFb->updateColorBuffer(cb3, 0, 0, mWidth/4, mHeight/4, GfxstreamFormat::R8G8B8A8_UNORM, forUpdate3.data());

    FrameBuffer::DisplayInfo info[] =
    {{cb1, -1, -1, (uint32_t)mWidth/2, (uint32_t)mHeight/2, 240},
     {cb2, -1, -1, (uint32_t)mWidth/4, (uint32_t)mHeight/2, 240},
     {cb3, -1, -1, (uint32_t)mWidth/4, (uint32_t)mHeight/4, 240}};

    uint32_t ids[] = {1, 2, 3};
    for (uint32_t i = 0; i < 3 ; i++) {
        EXPECT_EQ(0, mFb->createDisplay(&ids[i]));
        EXPECT_EQ(0, mFb->setDisplayPose(ids[i],
                                         info[i].pos_x,
                                         info[i].pos_y,
                                         info[i].width,
                                         info[i].height));
        EXPECT_EQ(0, mFb->setDisplayColorBuffer(ids[i], info[i].cb));
    }

    if (mUseSubWindow) {
        mFb->post(cb0);
        mWindow->messageLoop();
    }

    EXPECT_TRUE(mFb->bindContext(0, 0, 0));
    mFb->closeColorBuffer(cb0);
    mFb->closeColorBuffer(cb1);
    mFb->closeColorBuffer(cb2);
    mFb->closeColorBuffer(cb3);
    mFb->destroyDisplay(ids[0]);
    mFb->destroyDisplay(ids[1]);
    mFb->destroyDisplay(ids[2]);
    mFb->destroyEmulatedEglWindowSurface(surface);
}

class RenderThreadDeadlockTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        ASSERT_THAT(gfxstream::testing::SetupGraphicsTestEnvironment(), ::testing::IsTrue())
            << "Failed to configure graphics test environment!";
    }

    void SetUp() override {
        const EGLDispatch* egl = LazyLoadedEGLDispatch::get();
        ASSERT_NE(nullptr, egl);
        ASSERT_NE(nullptr, LazyLoadedGLESv2Dispatch::get());

        bool useHostGpu = shouldUseHostGpu();

        FeatureSet features = {};
        features.EglOnEgl.setEnabled(!useHostGpu);
        features.Vulkan.setEnabled(true);
        features.VulkanQueueSubmitWithCommands.setEnabled(true);

        gfxstream::base::setEnvironmentVariable("ANDROID_EMU_HEADLESS", "1");
        EXPECT_TRUE(FrameBuffer::initialize(256, 256, features, false));
    }

    void TearDown() override {
        FrameBuffer::finalize();
    }
};

TEST_F(RenderThreadDeadlockTest, ReproDeadlockOnTeardown) {
    auto fb = FrameBuffer::getFB();
    ASSERT_NE(nullptr, fb);
    if (!fb->hasEmulationVk()) {
        GTEST_SKIP() << "Vulkan emulation not supported on this host.";
    }

    const uint32_t contextId = 12345;
    fb->createGraphicsProcessResources(contextId);

    auto channel = std::make_unique<RenderChannelImpl>(nullptr, contextId);
    ASSERT_NE(nullptr, channel->renderThread());

    RenderChannel::Buffer buffer;
    uint32_t flags = 0;
    uint32_t opcode = 200000000; // OP_vkCreateInstance
    uint32_t packetLen = 12;
    uint32_t seqno = 2;

    buffer.resize(16);
    std::memcpy(buffer.data(), &flags, sizeof(flags));
    std::memcpy(buffer.data() + 4, &opcode, sizeof(opcode));
    std::memcpy(buffer.data() + 8, &packetLen, sizeof(packetLen));
    std::memcpy(buffer.data() + 12, &seqno, sizeof(seqno));

    channel->tryWrite(std::move(buffer));

    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    std::promise<void> teardownPromise;
    std::future<void> teardownFuture = teardownPromise.get_future();

    std::thread teardownThread([&]() {
        channel->stop();
        channel.reset();
        teardownPromise.set_value();
    });

    std::future_status status = teardownFuture.wait_for(std::chrono::seconds(3));
    if (status == std::future_status::timeout) {
        teardownThread.detach();
        ADD_FAILURE() << "Deadlock detected! Channel teardown timed out after 3 seconds.";
    } else {
        teardownThread.join();
    }

    fb->removeGraphicsProcessResources(contextId);
}

TEST_F(RenderThreadDeadlockTest, SharedInputStopCancelsMissingSequenceBeforeDestruction) {
    auto fb = FrameBuffer::getFB();
    ASSERT_NE(nullptr, fb);
    if (!fb->hasEmulationVk()) GTEST_SKIP();

    for (bool fromHost : {false, true}) {
        const uint32_t contextId = fromHost ? 12347 : 12346;
        fb->createGraphicsProcessResources(contextId);
        auto channel = std::make_unique<RenderChannelImpl>(nullptr, contextId);
        const uint32_t command[] = {0, 200000000, 12, 2};
        size_t offset = 0;
        channel->setGuestMemorySource([&](void* destination, size_t size) {
            const size_t count = std::min(size, sizeof(command) - offset);
            std::memcpy(destination, reinterpret_cast<const char*>(command) + offset, count);
            offset += count;
            return count;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ASSERT_FALSE(channel->renderThread()->isFinished());
        if (fromHost) channel->stopFromHost();
        else channel->stop();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (!channel->renderThread()->isFinished() &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(channel->renderThread()->isFinished()) << "fromHost=" << fromHost;
        channel.reset();
        fb->removeGraphicsProcessResources(contextId);
    }
}

TEST_F(RenderThreadDeadlockTest, NotificationsDoNotWaitForInputCopy) {
    std::promise<void> entered, release, notified;
    auto enteredFuture = entered.get_future();
    auto released = release.get_future().share();
    auto notifiedFuture = notified.get_future();
    std::atomic<bool> first{true};
    auto channel = std::make_unique<RenderChannelImpl>();
    channel->setGuestMemorySource([&](void*, size_t) -> size_t {
        if (first.exchange(false)) {
            entered.set_value();
            released.wait();
        }
        return 0;
    });
    EXPECT_EQ(std::future_status::ready, enteredFuture.wait_for(std::chrono::seconds(3)));
    std::thread notifier([&] { channel->notifyGuestWrite(); notified.set_value(); });
    EXPECT_EQ(std::future_status::ready, notifiedFuture.wait_for(std::chrono::seconds(1)));
    release.set_value();
    notifier.join();
    channel->stop();
}

TEST_F(RenderThreadDeadlockTest, CreditsDrainRepliesOnConsumerInBoundedBatches) {
    auto channel = std::make_unique<RenderChannelImpl>();
    std::atomic<bool> ready{false};
    std::promise<void> drained;
    auto complete = drained.get_future();
    constexpr size_t bytes = 4 * 1024 * 1024;
    size_t received = 0;
    const auto caller = std::this_thread::get_id();
    channel->setReceiveSink([&](const void* source, size_t size) -> size_t {
        if (!ready.load()) return 0;
        EXPECT_NE(caller, std::this_thread::get_id());
        EXPECT_LE(size, 64U * 1024);
        const auto* p = static_cast<const unsigned char*>(source);
        for (size_t i = 0; i < size; ++i) EXPECT_EQ(0x5a, p[i]);
        received += size;
        if (received == bytes) drained.set_value();
        return size;
    });
    RenderChannel::Buffer reply;
    reply.resize(bytes);
    std::memset(reply.data(), 0x5a, bytes);
    ASSERT_TRUE(channel->writeToGuest(std::move(reply)));
    ready.store(true);
    channel->notifyGuestWrite();
    EXPECT_EQ(std::future_status::ready, complete.wait_for(std::chrono::seconds(3)));
    channel->stop();
}

TEST_F(RenderThreadDeadlockTest, CreditsUnblockFullReplyQueue) {
    auto channel = std::make_unique<RenderChannelImpl>();
    std::atomic<bool> ready{false};
    channel->setReceiveSink([&](const void*, size_t size) { return ready.load() ? size : 0; });
    std::promise<void> started, done;
    auto startedFuture = started.get_future();
    auto doneFuture = done.get_future();
    std::thread producer([&] {
        for (unsigned i = 0; i < 40; ++i) {
            if (i == 18) started.set_value();
            RenderChannel::Buffer reply;
            reply.resize(4096);
            if (!channel->writeToGuest(std::move(reply))) break;
        }
        done.set_value();
    });
    // Filling the queue blocks the producer before it reaches buffer 18.
    EXPECT_EQ(std::future_status::timeout, startedFuture.wait_for(std::chrono::milliseconds(50)));
    ready.store(true);
    channel->notifyGuestWrite();
    const auto status = doneFuture.wait_for(std::chrono::seconds(3));
    EXPECT_EQ(std::future_status::ready, status);
    channel->stop();
    producer.join();
}

TEST_F(RenderThreadDeadlockTest, SharedInputCopiesIntoConsumerStorage) {
    std::promise<std::thread::id> consumed;
    auto ready = consumed.get_future();
    std::atomic<bool> first{true};
    auto channel = std::make_unique<RenderChannelImpl>();
    channel->setGuestMemorySource([&](void* destination, size_t size) -> size_t {
        if (!first.exchange(false)) return 0;
        EXPECT_GE(size, 4U);
        std::memset(destination, 0, 4);
        consumed.set_value(std::this_thread::get_id());
        return 4;
    });
    const auto status = ready.wait_for(std::chrono::seconds(3));
    EXPECT_EQ(std::future_status::ready, status);
    if (status == std::future_status::ready) EXPECT_NE(std::this_thread::get_id(), ready.get());
    channel->setGuestMemorySource({});
    channel->stop();
    channel.reset();
}

}  // namespace
}  // namespace host
}  // namespace gfxstream
