/// A direct view's driver as its renderer knows it: without keeping it alive.
struct WeakDirectFrameDriver {
    weak let driver: DirectFrameDriver?
}
