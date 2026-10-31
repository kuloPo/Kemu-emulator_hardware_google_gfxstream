// Copyright (C) 2016 The Android Open Source Project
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
#include "render_channel_impl.h"

#include <algorithm>
#include <assert.h>
#include <cstdlib>
#include <string.h>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

#include "gfxstream/host/graphics_driver_lock.h"
#include "render_thread.h"
#include "gfxstream/synchronization/Lock.h"

namespace gfxstream {
namespace host {
namespace {

using Buffer = RenderChannel::Buffer;
using State = RenderChannel::State;
using gfxstream::base::AutoLock;
using gfxstream::host::BufferQueueResult;

RenderChannel::IoResult
ToIoResult(BufferQueueResult result) {
    switch (result) {
        case BufferQueueResult::Ok: {
            return RenderChannel::IoResult::Ok;
        }
        case BufferQueueResult::TryAgain: {
            return RenderChannel::IoResult::TryAgain;
        }
        case BufferQueueResult::Error: {
            return RenderChannel::IoResult::Error;
        }
        case BufferQueueResult::Timeout: {
            return RenderChannel::IoResult::Timeout;
        }
    }
}

}  // namespace


// These constants correspond to the capacities of buffer queues
// used by each RenderChannelImpl instance. Benchmarking shows that
// it's important to have a large queue for guest -> host transfers,
// but a much smaller one works for host -> guest ones.
// Note: 32-bit Windows just doesn't have enough RAM to allocate optimal
// capacity.
#if defined(_WIN32) && !defined(_WIN64)
static constexpr size_t kGuestToHostQueueCapacity = 32U;
#else
static constexpr size_t kGuestToHostQueueCapacity = 1024U;
#endif
static constexpr size_t kHostToGuestQueueCapacity = 16U;

RenderChannelImpl::RenderChannelImpl(Stream* loadStream, uint32_t contextId)
    : mFromGuest(kGuestToHostQueueCapacity, mLock),
      mToGuest(kHostToGuestQueueCapacity, mLock) {
#ifdef _WIN32
    mGuestWriteEvent = CreateEvent(nullptr, TRUE, FALSE, nullptr);
    if (!mGuestWriteEvent) std::abort();
#endif
    if (loadStream) {
        mFromGuest.onLoadLocked(loadStream);
        mToGuest.onLoadLocked(loadStream);
        mState = (State)loadStream->getBe32();
        mWantedEvents = (State)loadStream->getBe32();
#ifndef NDEBUG
        // Make sure we're in a consistent state after loading.
        const auto state = mState;
        updateStateLocked();
        assert(state == mState);
#endif
    } else {
        updateStateLocked();
    }
    mRenderThread.reset(new RenderThread(this, loadStream, contextId));
    mRenderThread->start();
}

void RenderChannelImpl::setEventCallback(EventCallback&& callback) {
    mEventCallback = std::move(callback);
    notifyStateChangeLocked();
}

void RenderChannelImpl::setWantedEvents(State state) {
    AutoLock lock(mLock);
    mWantedEvents |= state;
    notifyStateChangeLocked();
}

RenderChannel::State RenderChannelImpl::state() const {
    AutoLock lock(mLock);
    return mState;
}

RenderChannelImpl::IoResult
RenderChannelImpl::tryWrite(Buffer&& buffer) {
    AutoLock lock(mLock);
    auto result = mFromGuest.tryPushLocked(std::move(buffer));
    if (result == BufferQueueResult::Ok) notifyGuestWrite();
    updateStateLocked();
    return ToIoResult(result);
}

void RenderChannelImpl::waitUntilWritable() {
    AutoLock lock(mLock);
    mFromGuest.waitUntilPushableLocked();
}

RenderChannelImpl::IoResult
RenderChannelImpl::tryRead(Buffer* buffer) {
    AutoLock lock(mLock);
    auto result = mToGuest.tryPopLocked(buffer);
    updateStateLocked();
    return ToIoResult(result);
}

RenderChannelImpl::IoResult
RenderChannelImpl::readBefore(Buffer* buffer, Duration waitUntilUs) {
    AutoLock lock(mLock);
    auto result = mToGuest.popLockedBefore(buffer, waitUntilUs);
    updateStateLocked();
    return ToIoResult(result);
}

void RenderChannelImpl::waitUntilReadable() {
    AutoLock lock(mLock);
    mToGuest.waitUntilPopableLocked();
}

void RenderChannelImpl::setReceiveSink(ReceiveSink sink) {
    AutoLock lock(mLock);
    mReceiveSink = std::move(sink);
    notifyGuestWrite();
}

void* RenderChannelImpl::guestWriteEvent() const {
    return mGuestWriteEvent;
}

void RenderChannelImpl::setGuestMemorySource(GuestMemorySource source) {
    AutoLock lock(mLock);
    mGuestMemorySource = std::move(source);
    notifyGuestWrite();
}

void RenderChannelImpl::notifyGuestWrite() {
#ifdef _WIN32
    SetEvent(mGuestWriteEvent);
#else
    std::lock_guard<std::mutex> lock(mGuestEventLock);
    mGuestEventSignaled = true;
    mGuestEventCondition.notify_all();
#endif
}

void RenderChannelImpl::resetGuestEvent() {
#ifdef _WIN32
    ResetEvent(mGuestWriteEvent);
#else
    std::lock_guard<std::mutex> lock(mGuestEventLock);
    mGuestEventSignaled = false;
#endif
}

void RenderChannelImpl::waitForGuestWrite(AutoLock& lock) {
    lock.unlock();
#ifdef _WIN32
    WaitForSingleObject(mGuestWriteEvent, INFINITE);
#else
    {
        std::unique_lock<std::mutex> eventLock(mGuestEventLock);
        mGuestEventCondition.wait(eventLock, [this] { return mGuestEventSignaled; });
    }
#endif
    lock.lock();
}

bool RenderChannelImpl::drainReceiveSinkLocked() {
    if (!mReceiveSink || mSnapshotPaused) return false;
    if (mReceiveOffset == mReceivePending.size()) {
        mReceivePending.clear();
        mReceiveOffset = 0;
        const bool full = !mToGuest.canPushLocked();
        if (mToGuest.tryPopLocked(&mReceivePending) != BufferQueueResult::Ok) return false;
        if (full) notifyGuestWrite();
    }
    const size_t remaining = std::min<size_t>(64 * 1024, mReceivePending.size() - mReceiveOffset);
    const size_t consumed = mReceiveSink(mReceivePending.data() + mReceiveOffset, remaining);
    assert(consumed <= remaining);
    mReceiveOffset += consumed;
    return consumed != 0;
}

void RenderChannelImpl::stop() {
    AutoLock lock(mLock);
    // A closed producer can no longer supply a missing decoder sequence.
    mRenderThread->requestStop();
    mFromGuest.closeLocked();
    mToGuest.closeLocked();
    mEventCallback = [](State state) {};
    mReceiveSink = {};
    mGuestMemorySource = {};
    notifyGuestWrite();
}

bool RenderChannelImpl::writeToGuest(Buffer&& buffer) {
    AutoLock lock(mLock);
    BufferQueueResult result;
    bool armed = false;
    for (;;) {
        result = mToGuest.tryPushLocked(std::move(buffer));
        if (result != BufferQueueResult::TryAgain) break;
        if (mReceiveSink) {
            if (!drainReceiveSinkLocked() && !mToGuest.canPushLocked()) {
                if (!armed) {
                    resetGuestEvent();
                    armed = true;
                    continue;
                }
                waitForGuestWrite(lock);
                armed = false;
            } else { lock.unlock(); lock.lock(); }
        } else {
            mToGuest.waitUntilPushableLocked();
        }
    }
    while (drainReceiveSinkLocked()) {
        lock.unlock();
        lock.lock();
    }
    updateStateLocked();
    notifyStateChangeLocked();
    return result == BufferQueueResult::Ok;
}

RenderChannelImpl::IoResult
RenderChannelImpl::readFromGuest(Buffer* buffer, bool blocking,
                                 void* destination, size_t* size) {
    AutoLock lock(mLock);
    const size_t capacity = size ? *size : 0;
    if (size) *size = 0;
    BufferQueueResult result;
    bool armed = false;
    for (;;) {
        if (drainReceiveSinkLocked()) {
            lock.unlock();
            lock.lock();
            continue;
        }
        result = mFromGuest.tryPopLocked(buffer);
        if (result != BufferQueueResult::TryAgain) break;
        if (!mSnapshotPaused && mGuestMemorySource && destination && capacity) {
            const size_t copied = mGuestMemorySource(destination, std::min<size_t>(capacity, 64 * 1024));
            if (copied == SIZE_MAX || copied > capacity) {
                result = BufferQueueResult::Error;
                break;
            }
            if (copied) {
                *size = copied;
                result = BufferQueueResult::Ok;
                break;
            }
        }
        if (!blocking) break;
        if (!armed) {
            // Recheck predicates after resetting, before sleeping on the event.
            resetGuestEvent();
            armed = true;
            continue;
        }
        waitForGuestWrite(lock);
        armed = false;
    }
    updateStateLocked();
    notifyStateChangeLocked();
    return ToIoResult(result);
}

void RenderChannelImpl::stopFromHost() {
    AutoLock lock(mLock);
    mRenderThread->requestStop();
    mFromGuest.closeLocked();
    mToGuest.closeLocked();
    mState |= State::Stopped;
    notifyStateChangeLocked();
    mEventCallback = [](State state) {};
    notifyGuestWrite();
}

bool RenderChannelImpl::isStopped() const {
    AutoLock lock(mLock);
    return (mState & State::Stopped) != 0;
}

RenderThread* RenderChannelImpl::renderThread() const {
    return mRenderThread.get();
}

void RenderChannelImpl::pausePreSnapshot() {
    AutoLock lock(mLock);
    mSnapshotPaused = true;
    mFromGuest.setSnapshotModeLocked(true);
    mToGuest.setSnapshotModeLocked(true);
    notifyGuestWrite();
}

void RenderChannelImpl::resume() {
    AutoLock lock(mLock);
    mSnapshotPaused = false;
    mFromGuest.setSnapshotModeLocked(false);
    mToGuest.setSnapshotModeLocked(false);
    notifyGuestWrite();
}

RenderChannelImpl::~RenderChannelImpl() {
    // Make sure the render thread is stopped before the channel is gone.
    mRenderThread->waitForFinished();
    {
        gfxstream::base::AutoLock lock(*graphicsDriverLock());
        mRenderThread->sendExitSignal();
        mRenderThread->wait();
    }
#ifdef _WIN32
    CloseHandle(mGuestWriteEvent);
#endif
}

void RenderChannelImpl::updateStateLocked() {
    State state = RenderChannel::State::Empty;

    if (mToGuest.canPopLocked()) {
        state |= State::CanRead;
    }
    if (mFromGuest.canPushLocked()) {
        state |= State::CanWrite;
    }
    if (mToGuest.isClosedLocked()) {
        state |= State::Stopped;
    }
    mState = state;
}

void RenderChannelImpl::notifyStateChangeLocked() {
    // Always report stop events, event if not explicitly asked for.
    State available = mState & (mWantedEvents | State::Stopped);
    if (available != 0) {
        mWantedEvents &= ~mState;
        mEventCallback(available);
    }
}

void RenderChannelImpl::onSave(gfxstream::Stream* stream) {
    AutoLock lock(mLock);
    mFromGuest.onSaveLocked(stream);
    mToGuest.onSaveLocked(stream, &mReceivePending, mReceiveOffset);
    stream->putBe32(static_cast<uint32_t>(mState));
    stream->putBe32(static_cast<uint32_t>(mWantedEvents));
    lock.unlock();
    mRenderThread->save(stream);
}

}  // namespace host
}  // namespace gfxstream
