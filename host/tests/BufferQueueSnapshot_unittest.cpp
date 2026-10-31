// Copyright 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "gfxstream/host/buffer_queue.h"
#include "gfxstream/host/mem_stream.h"
#include "render-utils/RenderChannel.h"
#include <gtest/gtest.h>
#include <cstring>
#include <string>

namespace gfxstream {
namespace host {
namespace {

using Buffer = RenderChannel::Buffer;

Buffer makeBuffer(const char* text) {
    Buffer buffer;
    buffer.resize_noinit(std::strlen(text));
    std::memcpy(buffer.data(), text, buffer.size());
    return buffer;
}

TEST(BufferQueueSnapshot, PendingSuffixPrecedesWrappedQueue) {
    base::Lock lock;
    base::AutoLock held(lock);
    BufferQueue<Buffer> original(2, lock);
    Buffer output;
    ASSERT_EQ(original.tryPushLocked(makeBuffer("discard")), BufferQueueResult::Ok);
    ASSERT_EQ(original.tryPushLocked(makeBuffer("second")), BufferQueueResult::Ok);
    ASSERT_EQ(original.tryPopLocked(&output), BufferQueueResult::Ok);
    ASSERT_EQ(original.tryPushLocked(makeBuffer("third")), BufferQueueResult::Ok);
    Buffer pending = makeBuffer("sent-first");
    MemStream stream;
    original.onSaveLocked(&stream, &pending, 5);
    stream.rewind();
    BufferQueue<Buffer> restored(2, lock);
    ASSERT_TRUE(restored.onLoadLocked(&stream));
    for (const char* expected : {"first", "second", "third"}) {
        ASSERT_EQ(restored.tryPopLocked(&output), BufferQueueResult::Ok);
        EXPECT_EQ(std::string(output.data(), output.size()), expected);
    }
    EXPECT_EQ(restored.tryPopLocked(&output), BufferQueueResult::TryAgain);
    ASSERT_EQ(original.tryPopLocked(&output), BufferQueueResult::Ok);
    EXPECT_EQ(std::string(output.data(), output.size()), "second");
}

TEST(BufferQueueSnapshot, FullyPublishedPrefixIsOmitted) {
    base::Lock lock;
    base::AutoLock held(lock);
    BufferQueue<Buffer> original(1, lock);
    ASSERT_EQ(original.tryPushLocked(makeBuffer("next")), BufferQueueResult::Ok);
    Buffer pending = makeBuffer("sent");
    MemStream stream;
    original.onSaveLocked(&stream, &pending, pending.size());
    stream.rewind();
    BufferQueue<Buffer> restored(1, lock);
    ASSERT_TRUE(restored.onLoadLocked(&stream));
    Buffer output;
    ASSERT_EQ(restored.tryPopLocked(&output), BufferQueueResult::Ok);
    EXPECT_EQ(std::string(output.data(), output.size()), "next");
    EXPECT_EQ(restored.tryPopLocked(&output), BufferQueueResult::TryAgain);
}

TEST(BufferQueueSnapshot, ClosedQueueDoesNotRestorePendingBytes) {
    base::Lock lock;
    base::AutoLock held(lock);
    BufferQueue<Buffer> original(1, lock);
    original.closeLocked();
    Buffer pending = makeBuffer("pending");
    MemStream stream;
    original.onSaveLocked(&stream, &pending, 0);
    stream.rewind();
    BufferQueue<Buffer> restored(1, lock);
    ASSERT_TRUE(restored.onLoadLocked(&stream));
    Buffer output;
    EXPECT_EQ(restored.tryPopLocked(&output), BufferQueueResult::Error);
}

}  // namespace
}  // namespace host
}  // namespace gfxstream
